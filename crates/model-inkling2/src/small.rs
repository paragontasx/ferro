//! Inkling's small GPU operations: the short convs (static and dynamic) and their tails,
//! the message gate's two elementwise halves, the position temperature τ, and the unit RMS per head. Each is one kernel
//! with one arithmetic at every row count: a row's bytes never depend on other rows. The depth attention, the L2 clip
//! and the tanh soft cap are generic and live in `ops` (`Ops::depth_attn`, `Ops::l2_clip`, `Ops::softcap`).

use gpu_rt::{Arg, Backend, Elem, TemplateValue, View};

use crate::gpu::{K, Kit, Result, count, exact, float, shape, ty};

const SHORT_CONV: K = K {
    name: "ik_short_conv",
    header: "",
    body: include_str!("../msl/short_conv.metal"),
    inputs: &[
        "tail", "x", "w", "proj", "resid", "conv_src", "count", "C", "K", "H", "div",
    ],
    outputs: &["out", "pending"],
};
const TAIL_ADVANCE: K = K {
    name: "ik_tail_advance",
    header: "",
    body: include_str!("../msl/tail_advance.metal"),
    inputs: &["src", "C", "K", "n"],
    outputs: &["tail"],
};
const TAIL_ADVANCE_BATCH: K = K {
    name: "ik_tail_advance_batch",
    header: "",
    body: include_str!("../msl/tail_advance_batch.metal"),
    inputs: &["pending", "path", "C", "K", "n", "spare", "V"],
    outputs: &["tails"],
};
const MSG_IN: K = K {
    name: "ik_msg_in",
    header: "",
    body: include_str!("../msl/msg_in.metal"),
    inputs: &["h", "m", "d", "eps"],
    outputs: &["out"],
};
const MSG_OUT: K = K {
    name: "ik_msg_out",
    header: "",
    body: include_str!("../msl/msg_out.metal"),
    inputs: &["f", "g", "h", "m", "count"],
    outputs: &["out"],
};
const TAU: K = K {
    name: "ik_tau",
    header: "",
    body: include_str!("../msl/tau.metal"),
    inputs: &["depths", "pos0", "rows", "alpha", "n_floor"],
    outputs: &["out"],
};
const MPP_HDR: &str = "\
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n\
using namespace mpp::tensor_ops;\n\
#pragma clang fp contract(off)\n";

const MSG_GATE_DOWN: K = K {
    name: "ik_msg_gate_down",
    header: "",
    body: include_str!("../msl/msg_gate_down.metal"),
    inputs: &["h", "m", "w", "rows", "slots", "d", "rank", "eps"],
    outputs: &["dd"],
};
const MSG_GATE_DOWN_NAX: K = K {
    name: "ik_msg_gate_down_nax",
    header: MPP_HDR,
    body: include_str!("../msl/msg_gate_down_nax.metal"),
    inputs: &["h", "m", "w", "rows", "slots", "d", "rank", "eps"],
    outputs: &["dd"],
};
const MSG_GATE_APPLY: K = K {
    name: "ik_msg_gate_apply",
    header: "",
    body: include_str!("../msl/msg_gate_apply.metal"),
    inputs: &["dd", "wf", "wg", "h", "m", "rows", "slots", "d", "rank"],
    outputs: &["out"],
};
const MSG_GATE_APPLY_NAX: K = K {
    name: "ik_msg_gate_apply_nax",
    header: MPP_HDR,
    body: include_str!("../msl/msg_gate_apply_nax.metal"),
    inputs: &["dd", "wf", "wg", "h", "m", "rows", "slots", "d", "rank"],
    outputs: &["out"],
};
const MSG_GATE_APPLY_NORM: K = K {
    name: "ik_msg_gate_apply_norm",
    header: IK_HFULL_COMMON,
    body: include_str!("../msl/msg_gate_apply_norm.metal"),
    inputs: &[
        "dd", "wf", "wg", "h", "m", "norm_w", "su0", "su1", "su2", "rows", "rank", "nw", "norm_eps",
    ],
    outputs: &["out", "x_rot", "c_out"],
};
const DEPTH_RMS_NORM: K = K {
    name: "ik_depth_rms_norm",
    header: "",
    body: include_str!("../msl/depth_rms_norm.metal"),
    inputs: &[
        "stack", "part", "q", "norm_w", "nb", "rows", "d", "nq", "nw", "scale", "rms_eps",
        "norm_eps",
    ],
    outputs: &["out", "out2", "stack_dst"],
};
const DEPTH_RMS_MSG4: K = K {
    name: "ik_depth_rms_msg4",
    header: "",
    body: include_str!("../msl/depth_rms_msg4.metal"),
    inputs: &["stack", "part", "q", "nb", "rows", "scale", "rms_eps"],
    outputs: &["out", "out2"],
};
const QR_CLIP: K = K {
    name: "ik_qr_clip",
    header: "",
    body: include_str!("../msl/qr_clip.metal"),
    inputs: &[
        "q_scale", "r_scale", "tau", "hq", "hd", "dr", "qk_clip", "rel_clip",
    ],
    outputs: &["q", "r"],
};
const IK_HFULL_COMMON: &str = include_str!("../msl/ik_hfull_common.metal");
const EMBED_RMS_NORM: K = K {
    name: "ik_embed_rms_norm",
    header: "",
    body: include_str!("../msl/embed_rms_norm.metal"),
    inputs: &["table", "ids", "w", "vocab", "d", "eps"],
    outputs: &["out"],
};
const DEPTH_RMS_HFULL: K = K {
    name: "ik_depth_rms_hfull",
    header: IK_HFULL_COMMON,
    body: include_str!("../msl/depth_rms_hfull.metal"),
    inputs: &[
        "stack", "part", "q", "norm_w", "su0", "su1", "su2", "nb", "rows", "nw", "scale",
        "rms_eps", "norm_eps",
    ],
    outputs: &["out", "x_rot", "c_out", "stack_dst"],
};
const NORM_HFULL: K = K {
    name: "ik_norm_hfull",
    header: IK_HFULL_COMMON,
    body: include_str!("../msl/norm_hfull.metal"),
    inputs: &[
        "x", "norm_w", "su0", "su1", "su2", "rows", "nw", "rms_eps", "norm_eps",
    ],
    outputs: &["out", "x_rot", "c_out", "stack_dst"],
};
const ATTN_SCONV_DEPTH_RMS: K = K {
    name: "ik_attn_sconv_depth_rms",
    header: IK_HFULL_COMMON,
    body: include_str!("../msl/attn_sconv_depth_rms.metal"),
    inputs: &[
        "tail",
        "a",
        "conv_w",
        "resid",
        "conv_src",
        "stack",
        "q",
        "norm_w",
        "su_inv",
        "nb",
        "rows",
        "stack_stride_rows",
        "row_off",
        "conv_k",
        "conv_div",
        "scale",
        "rms_eps",
        "norm_eps",
    ],
    outputs: &["r_out", "pending", "out", "x_rot", "c_out"],
};
const TAIL_ADVANCE_ALL4: K = K {
    name: "ik_tail_advance_all4",
    header: "",
    body: include_str!("../msl/tail_advance_all4.metal"),
    inputs: &[
        "p0", "p1", "p2", "p3", "path", "c_kv", "c_h", "K", "n", "spare", "V",
    ],
    outputs: &["t0", "t1", "t2", "t3"],
};
const PASS_MESSAGES_BODY: &str = include_str!("../msl/pass_messages.metal");

/// Largest conv kernel the tail kernel keeps in registers (`K − 1 ≤ 7`).
pub const MAX_CONV_K: u32 = 8;

/// Which short conv (§5.4, §5.5; tap orders in `docs/inkling2-forward-notes.md` U3).
pub enum Conv<'a, B: Backend> {
    /// `w` `[C][K]`, tap `j` on input `t − (K−1) + j`; out = `(Σ + x[t]) / √(K+1)`.
    Static { w: &'a View<B> },
    /// `w` `[K][C]` (`static_w`), `proj` F32 `[T][heads·K]` (`weight_proj(k_n)`); tap of lag `l` on channel `c` of
    /// head `h` = `w[l][c] + proj[t][h·K + l]` on input `t − l`; out = `(Σ + x[t]) / √(2K+1)`.
    Dynamic {
        w: &'a View<B>,
        proj: &'a View<B>,
        heads: u32,
    },
}

/// The divisor of a conv as the kernel takes it: `√(K+1)` (static) or `√(2K+1)` (dynamic), rounded once to FP32.
pub fn conv_div(dynamic: bool, k: u32) -> f32 {
    let n = if dynamic { 2 * k + 1 } else { k + 1 };
    (f64::from(n)).sqrt() as f32
}

/// The short conv over `[tail; x]`: `tail` F32 `[K−1][C]` (read only), `x` `[t][C]` any float type, `out` `[t][C]` BF16
/// or F32. The tail is not moved here: see [`tail_advance`] and the store's staging (§6.2).
#[allow(clippy::too_many_arguments)]
pub fn short_conv<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    conv: Conv<'_, B>,
    tail: &View<B>,
    x: &View<B>,
    t: u32,
    c: u32,
    k: u32,
    out: &View<B>,
) -> Result<()> {
    short_conv_stage_resid(kit, batch, conv, tail, x, t, c, k, out, None, None)
}

/// [`short_conv`] with optional inline staging of `float(x)` into `pending` (F32 `[t][C]`), eliminating a separate
/// `ops.cast` launch per conv in `Mode::Step`.
#[allow(clippy::too_many_arguments)]
pub fn short_conv_stage<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    conv: Conv<'_, B>,
    tail: &View<B>,
    x: &View<B>,
    t: u32,
    c: u32,
    k: u32,
    out: &View<B>,
    pending: Option<&View<B>>,
) -> Result<()> {
    short_conv_stage_resid(kit, batch, conv, tail, x, t, c, k, out, pending, None)
}

/// [`short_conv_stage`] with optional fused residual add `out = OutT(resid + conv)` (eliminating a separate `ops.add`
/// launch + barrier on every attention and MLP output conv, T21).
#[allow(clippy::too_many_arguments)]
pub fn short_conv_stage_resid<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    conv: Conv<'_, B>,
    tail: &View<B>,
    x: &View<B>,
    t: u32,
    c: u32,
    k: u32,
    out: &View<B>,
    pending: Option<&View<B>>,
    resid: Option<&View<B>>,
) -> Result<()> {
    short_conv_stage_resid_tree(
        kit, batch, conv, tail, x, t, c, k, out, pending, resid, None,
    )
}

/// [`short_conv_stage_resid`] with optional tree parent indices `conv_src` (`I32 [16 * 3]`, T21 F4).
#[allow(clippy::too_many_arguments)]
pub fn short_conv_stage_resid_tree<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    conv: Conv<'_, B>,
    tail: &View<B>,
    x: &View<B>,
    t: u32,
    c: u32,
    k: u32,
    out: &View<B>,
    pending: Option<&View<B>>,
    resid: Option<&View<B>>,
    conv_src: Option<&View<B>>,
) -> Result<()> {
    if t == 0 || c == 0 || !(2..=MAX_CONV_K).contains(&k) {
        return Err(shape(format!("short conv of T {t}, C {c}, K {k}")));
    }
    let n = count("short conv", u64::from(t) * u64::from(c))?;
    exact("tail", tail, Elem::F32, u64::from(k - 1) * u64::from(c))?;
    float("x", x, u64::from(n))?;
    let oe = float("out", out, u64::from(n))?;
    if !matches!(oe, Elem::BF16 | Elem::F32) {
        return Err(ops::OpsError::BadType {
            what: "out",
            elem: oe,
        });
    }
    if let Some(p) = pending {
        exact("pending", p, Elem::F32, u64::from(n))?;
    }
    if let Some(r) = resid {
        float("resid", r, u64::from(n))?;
    }
    let (dynamic, w, proj, heads) = match conv {
        Conv::Static { w } => {
            float("w", w, u64::from(c) * u64::from(k))?;
            (false, w, x, 1)
        }
        Conv::Dynamic { w, proj, heads } => {
            if heads == 0 || !c.is_multiple_of(heads) {
                return Err(shape(format!("dynamic conv of C {c} over {heads} heads")));
            }
            float("w", w, u64::from(k) * u64::from(c))?;
            exact(
                "proj",
                proj,
                Elem::F32,
                u64::from(t) * u64::from(heads) * u64::from(k),
            )?;
            (true, w, proj, heads)
        }
    };
    let stage = pending.is_some();
    let pend_view = pending.unwrap_or(out);
    let has_resid = resid.is_some();
    let resid_view = resid.unwrap_or(x);
    let is_tree = conv_src.is_some();
    let cs_view = conv_src.unwrap_or(x);
    SHORT_CONV.run(
        kit,
        batch,
        &[
            ("OutT", ty(oe)),
            ("PendT", ty(pend_view.elem)),
            ("DYN", TemplateValue::Bool(dynamic)),
            ("STAGE", TemplateValue::Bool(stage)),
            ("RESID", TemplateValue::Bool(has_resid)),
            ("TREE", TemplateValue::Bool(is_tree)),
        ],
        &[
            Arg::Buf(tail),
            Arg::Buf(x),
            Arg::Buf(w),
            Arg::Buf(proj),
            Arg::Buf(resid_view),
            Arg::Buf(cs_view),
            Arg::scalar_u32(n),
            Arg::scalar_u32(c),
            Arg::scalar_u32(k),
            Arg::scalar_u32(heads),
            Arg::scalar_f32(conv_div(dynamic, k)),
        ],
        &[out, pend_view],
        [n, 1, 1],
        [256, 1, 1],
    )
}

/// Batched [`tail_advance`] for all `visits` of one tail kind in a single launch: `tails` F32 `[visits][K-1][C]`,
/// `pending` F32 `[visits][spare][C]`.
#[allow(clippy::too_many_arguments)]
pub fn tail_advance_batch<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    tails: &View<B>,
    pending: &View<B>,
    n: u32,
    c: u32,
    k: u32,
    spare: u32,
    visits: u32,
) -> Result<()> {
    tail_advance_batch_path(kit, batch, tails, pending, None, n, c, k, spare, visits)
}

/// [`tail_advance_batch`] along an accepted tree `path` (`U32 [>= n]`, T21 F4).
#[allow(clippy::too_many_arguments)]
pub fn tail_advance_batch_path<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    tails: &View<B>,
    pending: &View<B>,
    path: Option<&View<B>>,
    n: u32,
    c: u32,
    k: u32,
    spare: u32,
    visits: u32,
) -> Result<()> {
    if n == 0 || visits == 0 {
        return Ok(());
    }
    if c == 0 || !(2..=MAX_CONV_K).contains(&k) || n > spare {
        return Err(shape(format!(
            "tail_advance_batch of C {c}, K {k}, n {n}, spare {spare}, V {visits}"
        )));
    }
    exact(
        "tails",
        tails,
        Elem::F32,
        u64::from(visits) * u64::from(k - 1) * u64::from(c),
    )?;
    exact(
        "pending",
        pending,
        Elem::F32,
        u64::from(visits) * u64::from(spare) * u64::from(c),
    )?;
    let has_path = path.is_some();
    let path_view = path.unwrap_or(pending);
    TAIL_ADVANCE_BATCH.run(
        kit,
        batch,
        &[("PATH", TemplateValue::Bool(has_path))],
        &[
            Arg::Buf(pending),
            Arg::Buf(path_view),
            Arg::scalar_u32(c),
            Arg::scalar_u32(k),
            Arg::scalar_u32(n),
            Arg::scalar_u32(spare),
            Arg::scalar_u32(visits),
        ],
        &[tails],
        [c, visits, 1],
        [256, 1, 1],
    )
}

/// In place: `tail` F32 `[K−1][C]` becomes the last `K−1` rows of `[tail; src[0..n]]`; `src` `[≥ n][C]` any float type
/// (its first `n` rows are read). `n = 0` leaves the tail as it is.
pub fn tail_advance<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    tail: &View<B>,
    src: &View<B>,
    n: u32,
    c: u32,
    k: u32,
) -> Result<()> {
    if c == 0 || !(2..=MAX_CONV_K).contains(&k) {
        return Err(shape(format!("tail of C {c}, K {k}")));
    }
    exact("tail", tail, Elem::F32, u64::from(k - 1) * u64::from(c))?;
    if !src.elem.is_float()
        || src.len < u64::from(n) * u64::from(c)
        || !src.len.is_multiple_of(u64::from(c))
    {
        return Err(shape(format!(
            "tail source of {} {:?} elements for {n} rows of {c}",
            src.len, src.elem
        )));
    }
    if n == 0 {
        return Ok(());
    }
    TAIL_ADVANCE.run(
        kit,
        batch,
        &[],
        &[
            Arg::Buf(src),
            Arg::scalar_u32(c),
            Arg::scalar_u32(k),
            Arg::scalar_u32(n),
        ],
        &[tail],
        [c, 1, 1],
        [256, 1, 1],
    )
}

/// The message gate's input (§5.3): `out[row] = concat(rms(h[row]), rms(m[row]))`, unweighted RMS with `eps`; `h` and
/// `m` `[rows][d]` any float types, `out` `[rows][2d]` BF16 or F32.
#[allow(clippy::too_many_arguments)]
pub fn msg_gate_in<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    h: &View<B>,
    m: &View<B>,
    rows: u32,
    d: u32,
    eps: f32,
    out: &View<B>,
) -> Result<()> {
    if rows == 0 || d == 0 {
        return Err(shape(format!("message gate input of {rows} × {d}")));
    }
    let n = u64::from(rows) * u64::from(d);
    count("message gate input", 2 * n)?;
    float("h", h, n)?;
    float("m", m, n)?;
    let oe = float("out", out, 2 * n)?;
    MSG_IN.run(
        kit,
        batch,
        &[("OutT", ty(oe))],
        &[
            Arg::Buf(h),
            Arg::Buf(m),
            Arg::scalar_u32(d),
            Arg::scalar_f32(eps),
        ],
        &[out],
        [rows * 256, 2, 1],
        [256, 1, 1],
    )
}

/// The message gate's output (§5.3): `out = (1 − tanh(f)) · h + tanh(g) · m` elementwise over `n` values; `f = F·d`,
/// `g = G·d` are the caller's linears of [`msg_gate_in`]'s output through `D`. Any float types; `out` may be `h`.
#[allow(clippy::too_many_arguments)]
pub fn msg_gate_out<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    f: &View<B>,
    g: &View<B>,
    h: &View<B>,
    m: &View<B>,
    out: &View<B>,
) -> Result<()> {
    let n = count("message gate", h.len)?;
    for (what, v) in [("f", f), ("g", g), ("h", h), ("m", m)] {
        float(what, v, u64::from(n))?;
    }
    let oe = float("out", out, u64::from(n))?;
    MSG_OUT.run(
        kit,
        batch,
        &[("OutT", ty(oe))],
        &[
            Arg::Buf(f),
            Arg::Buf(g),
            Arg::Buf(h),
            Arg::Buf(m),
            Arg::scalar_u32(n),
        ],
        &[out],
        [n, 1, 1],
        [256, 1, 1],
    )
}

/// τ of the rows at positions `pos0 ..`: `out` F32 `[rows]` = `1 + alpha · ln(max((pos + 1) / n_floor, 1))` (§5.4;
/// full visits multiply q and r by it after their clips: `Ops::l2_clip`'s `row_mult`).
pub fn tau<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    pos0: u32,
    rows: u32,
    alpha: f32,
    n_floor: f32,
    out: &View<B>,
) -> Result<()> {
    tau_tree(kit, batch, None, pos0, rows, alpha, n_floor, out)
}

/// [`tau`] with optional per-row `depths` (`U32 [>= rows]`) for tree verify (T21 F4).
#[allow(clippy::too_many_arguments)]
pub fn tau_tree<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    depths: Option<&View<B>>,
    pos0: u32,
    rows: u32,
    alpha: f32,
    n_floor: f32,
    out: &View<B>,
) -> Result<()> {
    count("tau", u64::from(rows))?;
    if u64::from(pos0) + u64::from(rows) > 1 << 24
        || n_floor.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater)
    {
        return Err(shape(format!(
            "tau at positions {pos0}+{rows}, n_floor {n_floor}"
        )));
    }
    exact("out", out, Elem::F32, u64::from(rows))?;
    let is_tree = depths.is_some();
    let dview = depths.unwrap_or(out);
    TAU.run(
        kit,
        batch,
        &[("TREE", TemplateValue::Bool(is_tree))],
        &[
            Arg::Buf(dview),
            Arg::scalar_u32(pos0),
            Arg::scalar_u32(rows),
            Arg::scalar_f32(alpha),
            Arg::scalar_f32(n_floor),
        ],
        &[out],
        [rows, 1, 1],
        [64, 1, 1],
    )
}

/// The unit RMS per head (§5.4 `v = rms(…)` per head): `ops`' weightless `rms_norm` over `rows · heads` rows of `hd`.
#[allow(clippy::too_many_arguments)]
pub fn rms_per_head<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    x: &View<B>,
    rows: u32,
    heads: u32,
    hd: u32,
    eps: f32,
    out: &View<B>,
) -> Result<()> {
    let n = count("rms per head", u64::from(rows) * u64::from(heads))?;
    kit.ops.rms_norm(batch, x, n, hd, None, eps, out)
}

/// Fused `msg_gate_in` + grouped `down` projection (`[rows][slots][d]` × 2 → `[rows][slots][rank]` F32, T21).
/// Tiles up to 8 rows per threadgroup for 8× weight reuse with 100% bit-exact row invariance.
#[allow(clippy::too_many_arguments)]
pub fn msg_gate_down<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    h: &View<B>,
    m: &View<B>,
    w: &View<B>,
    rows: u32,
    slots: u32,
    d: u32,
    rank: u32,
    eps: f32,
    dd: &View<B>,
) -> Result<()> {
    let n = u64::from(rows) * u64::from(slots) * u64::from(d);
    exact("h", h, Elem::F32, n)?;
    exact("m", m, Elem::F32, n)?;
    let wt = float(
        "w",
        w,
        u64::from(slots) * u64::from(rank) * u64::from(2 * d),
    )?;
    exact(
        "dd",
        dd,
        Elem::F32,
        u64::from(rows) * u64::from(slots) * u64::from(rank),
    )?;
    let tr = if rows == 1 { 1u32 } else { 4u32 };
    MSG_GATE_DOWN.run(
        kit,
        batch,
        &[("WT", ty(wt)), ("TR", crate::gpu::int(tr))],
        &[
            Arg::Buf(h),
            Arg::Buf(m),
            Arg::Buf(w),
            Arg::scalar_u32(rows),
            Arg::scalar_u32(slots),
            Arg::scalar_u32(d),
            Arg::scalar_u32(rank),
            Arg::scalar_f32(eps),
        ],
        &[dd],
        [rank.div_ceil(4) * 128, rows.div_ceil(tr), slots],
        [128, 1, 1],
    )
}

/// Fused grouped `forget` + `gain` projections + `msg_gate_out` (`[rows][slots][rank]` → `[rows][slots][d]` F32, T21).
/// Requires `rank <= 128` and `wf.elem == wg.elem`.
#[allow(clippy::too_many_arguments)]
pub fn msg_gate_apply<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    dd: &View<B>,
    wf: &View<B>,
    wg: &View<B>,
    h: &View<B>,
    m: &View<B>,
    rows: u32,
    slots: u32,
    d: u32,
    rank: u32,
    out: &View<B>,
) -> Result<()> {
    if rank == 0 || rank > 128 {
        return Err(shape(format!("msg_gate_apply rank {rank} > 128")));
    }
    let n = u64::from(rows) * u64::from(slots) * u64::from(d);
    let wlen = u64::from(slots) * u64::from(d) * u64::from(rank);
    exact(
        "dd",
        dd,
        Elem::F32,
        u64::from(rows) * u64::from(slots) * u64::from(rank),
    )?;
    let wt = float("wf", wf, wlen)?;
    exact("wg", wg, wt, wlen)?;
    exact("h", h, Elem::F32, n)?;
    exact("m", m, Elem::F32, n)?;
    exact("out", out, Elem::F32, n)?;
    let tr = if rows == 1 { 1u32 } else { 4u32 };
    MSG_GATE_APPLY.run(
        kit,
        batch,
        &[("WT", ty(wt)), ("TR", crate::gpu::int(tr))],
        &[
            Arg::Buf(dd),
            Arg::Buf(wf),
            Arg::Buf(wg),
            Arg::Buf(h),
            Arg::Buf(m),
            Arg::scalar_u32(rows),
            Arg::scalar_u32(slots),
            Arg::scalar_u32(d),
            Arg::scalar_u32(rank),
        ],
        &[out],
        [d.div_ceil(64) * 64, rows.div_ceil(tr), slots],
        [64, 1, 1],
    )
}

/// Prefill NAX variant of [`msg_gate_down`]: uses mixed `matmul2d(half x2, bfloat)` when
/// `kit.has_nax() && w.elem == Elem::BF16 && d % 128 == 0 && rank <= 128` for ALL prefill row
/// counts (22-bit FP32 precision, 0-ULP chunk-invariant across `1..=2048` rows).
#[allow(clippy::too_many_arguments)]
pub fn msg_gate_down_prefill<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    h: &View<B>,
    m: &View<B>,
    w: &View<B>,
    rows: u32,
    slots: u32,
    d: u32,
    rank: u32,
    eps: f32,
    dd: &View<B>,
) -> Result<()> {
    if !kit.has_nax() || w.elem != Elem::BF16 || !d.is_multiple_of(128) || rank == 0 || rank > 128 {
        return msg_gate_down(kit, batch, h, m, w, rows, slots, d, rank, eps, dd);
    }
    let n = u64::from(rows) * u64::from(slots) * u64::from(d);
    exact("h", h, Elem::F32, n)?;
    exact("m", m, Elem::F32, n)?;
    exact(
        "w",
        w,
        Elem::BF16,
        u64::from(slots) * u64::from(rank) * u64::from(2 * d),
    )?;
    exact(
        "dd",
        dd,
        Elem::F32,
        u64::from(rows) * u64::from(slots) * u64::from(rank),
    )?;
    let tn = if rank <= 64 { 64u32 } else { 128u32 };
    MSG_GATE_DOWN_NAX.run(
        kit,
        batch,
        &[("TN", crate::gpu::int(tn))],
        &[
            Arg::Buf(h),
            Arg::Buf(m),
            Arg::Buf(w),
            Arg::scalar_u32(rows),
            Arg::scalar_u32(slots),
            Arg::scalar_u32(d),
            Arg::scalar_u32(rank),
            Arg::scalar_f32(eps),
        ],
        &[dd],
        [
            count("msg gate down nax", u64::from(rows.div_ceil(32)) * 128)?,
            slots,
            1,
        ],
        [128, 1, 1],
    )
}

/// Prefill NAX variant of [`msg_gate_apply`]: uses mixed `matmul2d(half x2, bfloat)` for both
/// `forget` and `gain` + inline tanh epilogue when `kit.has_nax() && wf.elem == Elem::BF16 && rank <= 128`.
#[allow(clippy::too_many_arguments)]
pub fn msg_gate_apply_prefill<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    dd: &View<B>,
    wf: &View<B>,
    wg: &View<B>,
    h: &View<B>,
    m: &View<B>,
    rows: u32,
    slots: u32,
    d: u32,
    rank: u32,
    out: &View<B>,
) -> Result<()> {
    if !kit.has_nax() || wf.elem != Elem::BF16 || wg.elem != Elem::BF16 || rank == 0 || rank > 128 {
        return msg_gate_apply(kit, batch, dd, wf, wg, h, m, rows, slots, d, rank, out);
    }
    let n = u64::from(rows) * u64::from(slots) * u64::from(d);
    let wlen = u64::from(slots) * u64::from(d) * u64::from(rank);
    exact(
        "dd",
        dd,
        Elem::F32,
        u64::from(rows) * u64::from(slots) * u64::from(rank),
    )?;
    exact("wf", wf, Elem::BF16, wlen)?;
    exact("wg", wg, Elem::BF16, wlen)?;
    exact("h", h, Elem::F32, n)?;
    exact("m", m, Elem::F32, n)?;
    exact("out", out, Elem::F32, n)?;
    let tm = 32u32;
    let max_k = if rank <= 64 { 64u32 } else { 128u32 };
    let tn = 64u32;
    MSG_GATE_APPLY_NAX.run(
        kit,
        batch,
        &[
            ("TM", crate::gpu::int(tm)),
            ("TN", crate::gpu::int(tn)),
            ("MAX_K", crate::gpu::int(max_k)),
        ],
        &[
            Arg::Buf(dd),
            Arg::Buf(wf),
            Arg::Buf(wg),
            Arg::Buf(h),
            Arg::Buf(m),
            Arg::scalar_u32(rows),
            Arg::scalar_u32(slots),
            Arg::scalar_u32(d),
            Arg::scalar_u32(rank),
        ],
        &[out],
        [
            count("msg gate apply nax", u64::from(d.div_ceil(tn)) * 128)?,
            rows.div_ceil(tm),
            slots,
        ],
        [128, 1, 1],
    )
}

/// Fused depth attention with optional inline unweighted RMS of `part`, optional boundary stack write,
/// optional weighted output RMS norm (`[nq][rows][d]`), and optional 3+1 message split (T21).
/// Requires `d % 4 == 0 && d <= 8192`, F32 `stack`/`part`/`q`/`out`.
#[allow(clippy::too_many_arguments)]
pub fn depth_rms_norm<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    stack: &View<B>,
    nb: u32,
    part: &View<B>,
    in_rms: bool,
    rms_eps: f32,
    stack_dst: Option<&View<B>>,
    rows: u32,
    d: u32,
    q: &View<B>,
    nq: u32,
    scale: f32,
    norm_w: Option<(&View<B>, f32)>,
    out: &View<B>,
    out2: Option<&View<B>>,
) -> Result<()> {
    if !d.is_multiple_of(4) || d > 8192 || nq == 0 {
        return Err(shape(format!("depth_rms_norm d={d} nq={nq}")));
    }
    let write_stack = stack_dst.is_some();
    let out_norm = norm_w.is_some();
    let split_msg = out2.is_some();
    if in_rms
        && !write_stack
        && !out_norm
        && split_msg
        && nq == 4
        && nb <= 4
        && d > 0
        && d.is_multiple_of(128)
        && d <= 4096
    {
        let num_sgs = d / 128;
        let tg = num_sgs * 32;
        return DEPTH_RMS_MSG4.run(
            kit,
            batch,
            &[
                ("K_DIM", crate::gpu::int(d)),
                ("NUM_SGS", crate::gpu::int(num_sgs)),
            ],
            &[
                Arg::Buf(stack),
                Arg::Buf(part),
                Arg::Buf(q),
                Arg::scalar_u32(nb),
                Arg::scalar_u32(rows),
                Arg::scalar_f32(scale),
                Arg::scalar_f32(rms_eps),
            ],
            &[out, out2.expect("checked")],
            [
                count("depth rms msg4", u64::from(rows) * u64::from(tg))?,
                1,
                1,
            ],
            [tg, 1, 1],
        );
    }
    let (nw_view, nw_cnt, norm_eps) = match norm_w {
        Some((w, e)) => (w, (w.len / u64::from(d)) as u32, e),
        None => (q, 1u32, rms_eps),
    };
    let sdst = stack_dst.unwrap_or(out);
    let o2 = out2.unwrap_or(out);
    DEPTH_RMS_NORM.run(
        kit,
        batch,
        &[
            ("IN_RMS", TemplateValue::Bool(in_rms)),
            ("WRITE_STACK", TemplateValue::Bool(write_stack)),
            ("OUT_NORM", TemplateValue::Bool(out_norm)),
            ("SPLIT_MSG", TemplateValue::Bool(split_msg)),
            ("NWT", ty(nw_view.elem)),
        ],
        &[
            Arg::Buf(stack),
            Arg::Buf(part),
            Arg::Buf(q),
            Arg::Buf(nw_view),
            Arg::scalar_u32(nb),
            Arg::scalar_u32(rows),
            Arg::scalar_u32(d),
            Arg::scalar_u32(nq),
            Arg::scalar_u32(nw_cnt),
            Arg::scalar_f32(scale),
            Arg::scalar_f32(rms_eps),
            Arg::scalar_f32(norm_eps),
        ],
        &[out, o2, sdst],
        [count("depth rms norm", u64::from(rows) * 512)?, nq, 1],
        [512, 1, 1],
    )
}

/// Fused in-place scaled L2-clip (with optional full-layer `tau`) for Q `[rows][hq][hd]` and R `[rows][hq][dr]` (T21).
#[allow(clippy::too_many_arguments)]
pub fn qr_clip<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    q: &View<B>,
    r: &View<B>,
    q_scale: &View<B>,
    r_scale: &View<B>,
    tau: Option<&View<B>>,
    rows: u32,
    hq: u32,
    hd: u32,
    dr: u32,
    qk_clip: f32,
    rel_clip: f32,
) -> Result<()> {
    let has_tau = tau.is_some();
    let tau_view = tau.unwrap_or(q_scale);
    QR_CLIP.run(
        kit,
        batch,
        &[("HAS_TAU", TemplateValue::Bool(has_tau))],
        &[
            Arg::Buf(q_scale),
            Arg::Buf(r_scale),
            Arg::Buf(tau_view),
            Arg::scalar_u32(hq),
            Arg::scalar_u32(hd),
            Arg::scalar_u32(dr),
            Arg::scalar_f32(qk_clip),
            Arg::scalar_f32(rel_clip),
        ],
        &[q, r],
        [count("qr clip", u64::from(hq) * 32)?, rows, 2],
        [32, 1, 1],
    )
}

/// Fused `ops::gather_rows(table, ids)` + `ops::rms_norm(..., w, eps -> out F32)` in ONE launch
/// (0-ULP bit-identical to separate gather + rms_norm; eliminates `emb` scratch and 1 barrier).
#[allow(clippy::too_many_arguments)]
pub fn embed_rms_norm<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    table: &View<B>,
    vocab: u32,
    ids: &View<B>,
    w: &View<B>,
    rows: u32,
    d: u32,
    eps: f32,
    out: &View<B>,
) -> Result<()> {
    if rows == 0 || d == 0 || vocab == 0 {
        return Err(shape(format!("embed_rms_norm {rows}x{d} vocab={vocab}")));
    }
    float("table", table, u64::from(vocab) * u64::from(d))?;
    exact("ids", ids, Elem::U32, u64::from(rows))?;
    float("w", w, u64::from(d))?;
    exact("out", out, Elem::F32, u64::from(rows) * u64::from(d))?;
    EMBED_RMS_NORM.run(
        kit,
        batch,
        &[],
        &[
            Arg::Buf(table),
            Arg::Buf(ids),
            Arg::Buf(w),
            Arg::scalar_u32(vocab),
            Arg::scalar_u32(d),
            Arg::scalar_f32(eps),
        ],
        &[out],
        [count("embed rms norm", u64::from(rows) * 256)?, 1, 1],
        [256, 1, 1],
    )
}

/// Fused `depth_rms_norm(IN_RMS=true, OUT_NORM=true)` + HR-NAX full-row rotation `Q(H_128 -> P -> H_128)`
/// into ONE dispatch (`nq` is 1 or 3, `d % 128 == 0 && d <= 4096`), writing `out [nq][rows][d]`,
/// `x_rot [nq][rows][d]` (F16), `c_out [nq][rows]` (F32), and optional `stack_dst [rows][d]`.
#[allow(clippy::too_many_arguments)]
pub fn depth_rms_hfull<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    stack: &View<B>,
    nb: u32,
    part: &View<B>,
    rms_eps: f32,
    stack_dst: Option<&View<B>>,
    rows: u32,
    d: u32,
    q: &View<B>,
    nq: u32,
    scale: f32,
    norm_w: &View<B>,
    norm_eps: f32,
    su: [&View<B>; 3],
    out: &View<B>,
    x_rot: &View<B>,
    c_out: &View<B>,
) -> Result<()> {
    if !d.is_multiple_of(128) || d == 0 || d > 4096 || (nq != 1 && nq != 3) {
        return Err(shape(format!("depth_rms_hfull d={d} nq={nq}")));
    }
    let num_sgs = d / 128;
    let tg = num_sgs * 32;
    let nw_cnt = (norm_w.len / u64::from(d)) as u32;
    let write_stack = stack_dst.is_some();
    let sdst = stack_dst.unwrap_or(out);
    DEPTH_RMS_HFULL.run(
        kit,
        batch,
        &[
            ("K_DIM", crate::gpu::int(d)),
            ("NUM_SGS", crate::gpu::int(num_sgs)),
            ("NQ", crate::gpu::int(nq)),
            ("WRITE_STACK", TemplateValue::Bool(write_stack)),
            ("NWT", ty(norm_w.elem)),
        ],
        &[
            Arg::Buf(stack),
            Arg::Buf(part),
            Arg::Buf(q),
            Arg::Buf(norm_w),
            Arg::Buf(su[0]),
            Arg::Buf(su[1]),
            Arg::Buf(su[2]),
            Arg::scalar_u32(nb),
            Arg::scalar_u32(rows),
            Arg::scalar_u32(nw_cnt),
            Arg::scalar_f32(scale),
            Arg::scalar_f32(rms_eps),
            Arg::scalar_f32(norm_eps),
        ],
        &[out, x_rot, c_out, sdst],
        [
            count("depth rms hfull", u64::from(rows) * u64::from(tg))?,
            nq,
            1,
        ],
        [tg, 1, 1],
    )
}

/// Unified fused RMSNorm (+ optional unweighted `stack_dst` write for layer 0) + HR-NAX full-row rotation
/// for `slots` in `{1, 3}` (`d % 128 == 0 && d <= 4096`).
#[allow(clippy::too_many_arguments)]
pub fn norm_hfull<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    x: &View<B>,
    norm_w: &View<B>,
    su: [&View<B>; 3],
    rows: u32,
    d: u32,
    slots: u32,
    rms_eps: f32,
    norm_eps: f32,
    stack_dst: Option<&View<B>>,
    out: &View<B>,
    x_rot: &View<B>,
    c_out: &View<B>,
) -> Result<()> {
    if !d.is_multiple_of(128) || d == 0 || d > 4096 || (slots != 1 && slots != 3) {
        return Err(shape(format!("norm_hfull d={d} slots={slots}")));
    }
    let num_sgs = d / 128;
    let tg = num_sgs * 32;
    let nw_cnt = (norm_w.len / u64::from(d)) as u32;
    let write_stack = stack_dst.is_some();
    let sdst = stack_dst.unwrap_or(out);
    NORM_HFULL.run(
        kit,
        batch,
        &[
            ("K_DIM", crate::gpu::int(d)),
            ("NUM_SGS", crate::gpu::int(num_sgs)),
            ("SLOTS", crate::gpu::int(slots)),
            ("WRITE_STACK", TemplateValue::Bool(write_stack)),
            ("HALF_OUT", TemplateValue::Bool(false)),
            ("NWT", ty(norm_w.elem)),
        ],
        &[
            Arg::Buf(x),
            Arg::Buf(norm_w),
            Arg::Buf(su[0]),
            Arg::Buf(su[1]),
            Arg::Buf(su[2]),
            Arg::scalar_u32(rows),
            Arg::scalar_u32(nw_cnt),
            Arg::scalar_f32(rms_eps),
            Arg::scalar_f32(norm_eps),
        ],
        &[out, x_rot, c_out, sdst],
        [
            count("norm hfull", u64::from(rows) * u64::from(tg))?,
            slots,
            1,
        ],
        [tg, 1, 1],
    )
}

/// Fused RMSNorm (weighted by `norm_w`, `norm_eps`) writing the normed rows to `out` (F32) and the
/// same values as F16 to `x16`: the MLP input of a native-expert layer (Plan N), one dispatch
/// (`d % 128 == 0 && d <= 4096`).
#[allow(clippy::too_many_arguments)]
pub fn norm_half<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    x: &View<B>,
    norm_w: &View<B>,
    rows: u32,
    d: u32,
    norm_eps: f32,
    out: &View<B>,
    x16: &View<B>,
) -> Result<()> {
    if !d.is_multiple_of(128) || d == 0 || d > 4096 {
        return Err(shape(format!("norm_half d={d}")));
    }
    if x16.elem != Elem::F16 || x16.len != u64::from(rows) * u64::from(d) {
        return Err(shape(format!("norm_half x16 {} x {:?}", x16.len, x16.elem)));
    }
    let num_sgs = d / 128;
    let tg = num_sgs * 32;
    NORM_HFULL.run(
        kit,
        batch,
        &[
            ("K_DIM", crate::gpu::int(d)),
            ("NUM_SGS", crate::gpu::int(num_sgs)),
            ("SLOTS", crate::gpu::int(1)),
            ("WRITE_STACK", TemplateValue::Bool(false)),
            ("HALF_OUT", TemplateValue::Bool(true)),
            ("NWT", ty(norm_w.elem)),
        ],
        &[
            Arg::Buf(x),
            Arg::Buf(norm_w),
            Arg::Buf(x16),
            Arg::Buf(x16),
            Arg::Buf(x16),
            Arg::scalar_u32(rows),
            Arg::scalar_u32((norm_w.len / u64::from(d)) as u32),
            Arg::scalar_f32(norm_eps),
            Arg::scalar_f32(norm_eps),
        ],
        &[out, x16, out, out],
        [count("norm half", u64::from(rows) * u64::from(tg))?, 1, 1],
        [tg, 1, 1],
    )
}

/// Output mode for [`msg_gate_apply_norm`].
pub enum GateNormOut<'a, B: Backend> {
    /// F32 `out` (`[slots, rows, d]`) only (`N1` BF16 attn and `F32`-act native/plain MLP).
    F32Only,
    /// F32 `out` + F16 `x16` copy (`[slots, rows, d]`, `F16`-act native experts).
    HalfCopy(&'a View<B>),
    /// F32 `out` + HR-NAX full-row rotation `(su, x_rot, c_out)` (`SpeedV1` / `Q1`).
    Hfull {
        su: [&'a View<B>; 3],
        x_rot: &'a View<B>,
        c_out: &'a View<B>,
    },
}

/// Decode-only fused `msg_gate_apply` + weighted RMSNorm (+ optional F16 copy or HR-NAX full-row rotation).
/// Replaces `ik_msg_gate_apply` + `ik_norm_split` / `ik_norm_hfull` / `ops::rms_norm` with 1 dispatch and
/// strict 0-ULP row invariance across `rows = 1..=16`.
#[allow(clippy::too_many_arguments)]
pub fn msg_gate_apply_norm<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    dd: &View<B>,
    wf: &View<B>,
    wg: &View<B>,
    h: &View<B>,
    m: &View<B>,
    norm_w: &View<B>,
    rows: u32,
    slots: u32,
    d: u32,
    rank: u32,
    norm_eps: f32,
    out: &View<B>,
    extra_out: GateNormOut<'_, B>,
) -> Result<()> {
    if !d.is_multiple_of(128)
        || d == 0
        || d > 4096
        || (slots != 1 && slots != 3)
        || rows == 0
        || rank == 0
        || rank > 128
        || wf.elem != wg.elem
    {
        return Err(shape(format!(
            "msg_gate_apply_norm d={d} slots={slots} rows={rows} rank={rank}"
        )));
    }
    let n = u64::from(rows) * u64::from(slots) * u64::from(d);
    let wlen = u64::from(slots) * u64::from(d) * u64::from(rank);
    exact(
        "dd",
        dd,
        Elem::F32,
        u64::from(rows) * u64::from(slots) * u64::from(rank),
    )?;
    if wf.len != wlen || wg.len != wlen {
        return Err(shape(format!("msg_gate_apply_norm wf/wg len != {wlen}")));
    }
    exact("h", h, Elem::F32, n)?;
    exact("m", m, Elem::F32, n)?;
    exact("out", out, Elem::F32, n)?;
    let nw_cnt = (norm_w.len / u64::from(d)) as u32;
    let num_sgs = d / 128;
    let tg = num_sgs * 32;
    let (out_mode, su0, su1, su2, x_rot, c_out) = match extra_out {
        GateNormOut::F32Only => (0i32, out, out, out, out, out),
        GateNormOut::HalfCopy(x16) => {
            exact("x16", x16, Elem::F16, n)?;
            (1i32, x16, x16, x16, x16, out)
        }
        GateNormOut::Hfull { su, x_rot, c_out } => {
            exact("x_rot", x_rot, Elem::F16, n)?;
            exact(
                "c_out",
                c_out,
                Elem::F32,
                u64::from(rows) * u64::from(slots),
            )?;
            (2i32, su[0], su[1], su[2], x_rot, c_out)
        }
    };
    MSG_GATE_APPLY_NORM.run(
        kit,
        batch,
        &[
            ("K_DIM", crate::gpu::int(d)),
            ("NUM_SGS", crate::gpu::int(num_sgs)),
            ("SLOTS", crate::gpu::int(slots)),
            ("OUT_MODE", TemplateValue::Int(out_mode)),
            ("WT", ty(wf.elem)),
            ("NWT", ty(norm_w.elem)),
        ],
        &[
            Arg::Buf(dd),
            Arg::Buf(wf),
            Arg::Buf(wg),
            Arg::Buf(h),
            Arg::Buf(m),
            Arg::Buf(norm_w),
            Arg::Buf(su0),
            Arg::Buf(su1),
            Arg::Buf(su2),
            Arg::scalar_u32(rows),
            Arg::scalar_u32(rank),
            Arg::scalar_u32(nw_cnt),
            Arg::scalar_f32(norm_eps),
        ],
        &[out, x_rot, c_out],
        [
            count("msg gate apply norm", u64::from(rows) * u64::from(tg))?,
            slots,
            1,
        ],
        [tg, 1, 1],
    )
}

/// Fused post-attention static `short_conv` (+ optional pending staging, residual add, VerifyTree)
/// + `depth_rms_norm(stack, r, mlp_q)` + optional `mlp_norm` + optional HR-NAX `gate_up_su` rotation,
///   or (`half_out`, native experts) the normed rows as F16.
#[allow(clippy::too_many_arguments)]
pub fn attn_sconv_depth_rms<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    tail: &View<B>,
    a: &View<B>,
    conv_w: &View<B>,
    resid: Option<&View<B>>,
    conv_src: Option<&View<B>>,
    pending: Option<&View<B>>,
    stack: &View<B>,
    nb: u32,
    rows: u32,
    stack_stride_rows: u32,
    row_off: u32,
    d: u32,
    conv_k: u32,
    q: &View<B>,
    scale: f32,
    rms_eps: f32,
    norm_w: Option<(&View<B>, f32)>,
    hfull_out: Option<(&View<B>, &View<B>, &View<B>)>,
    half_out: Option<&View<B>>,
    r_out: &View<B>,
    out: &View<B>,
) -> Result<()> {
    if !d.is_multiple_of(128) || d == 0 || d > 4096 || rows == 0 {
        return Err(shape(format!("attn_sconv_depth_rms d={d} rows={rows}")));
    }
    if hfull_out.is_some() && half_out.is_some() {
        return Err(shape(
            "attn_sconv_depth_rms: hfull and half outputs together".into(),
        ));
    }
    let num_sgs = d / 128;
    let tg = num_sgs * 32;
    let stage = pending.is_some();
    let has_resid = resid.is_some();
    let is_tree = conv_src.is_some();
    let out_norm = norm_w.is_some();
    let out_hfull = out_norm && hfull_out.is_some();
    let out_half = out_norm && half_out.is_some();
    let (nw_view, norm_eps) = norm_w.unwrap_or((q, rms_eps));
    let (su_view, x_rot_view, c_out_view) = match (hfull_out, half_out) {
        (Some(h), _) => h,
        (None, Some(x16)) => (q, x16, out),
        (None, None) => (q, out, out),
    };
    let resid_view = resid.unwrap_or(a);
    let cs_view = conv_src.unwrap_or(a);
    let pend_view = pending.unwrap_or(r_out);
    ATTN_SCONV_DEPTH_RMS.run(
        kit,
        batch,
        &[
            ("K_DIM", crate::gpu::int(d)),
            ("NUM_SGS", crate::gpu::int(num_sgs)),
            ("STAGE", TemplateValue::Bool(stage)),
            ("RESID", TemplateValue::Bool(has_resid)),
            ("TREE", TemplateValue::Bool(is_tree)),
            ("OUT_NORM", TemplateValue::Bool(out_norm)),
            ("OUT_HFULL", TemplateValue::Bool(out_hfull)),
            ("OUT_HALF", TemplateValue::Bool(out_half)),
            ("ConvWT", ty(conv_w.elem)),
            ("NWT", ty(nw_view.elem)),
        ],
        &[
            Arg::Buf(tail),
            Arg::Buf(a),
            Arg::Buf(conv_w),
            Arg::Buf(resid_view),
            Arg::Buf(cs_view),
            Arg::Buf(stack),
            Arg::Buf(q),
            Arg::Buf(nw_view),
            Arg::Buf(su_view),
            Arg::scalar_u32(nb),
            Arg::scalar_u32(rows),
            Arg::scalar_u32(stack_stride_rows),
            Arg::scalar_u32(row_off),
            Arg::scalar_u32(conv_k),
            Arg::scalar_f32(conv_div(false, conv_k)),
            Arg::scalar_f32(scale),
            Arg::scalar_f32(rms_eps),
            Arg::scalar_f32(norm_eps),
        ],
        &[r_out, pend_view, out, x_rot_view, c_out_view],
        [
            count("attn sconv depth rms", u64::from(rows) * u64::from(tg))?,
            1,
            1,
        ],
        [tg, 1, 1],
    )
}

/// Computes all `q_alls.len()` (`1..=12`) core layers' cross-pass messages `(m3_all, mm_all)` in ONE
/// dispatch directly from the previous pass's `stack` and unnormed `part` (inline `IN_RMS=true`).
#[allow(clippy::too_many_arguments)]
pub fn pass_messages<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    stack: &View<B>,
    nb: u32,
    part: &View<B>,
    q_alls: &[&View<B>],
    rows: u32,
    d: u32,
    scale: f32,
    rms_eps: f32,
    m3_all: &View<B>,
    mm_all: &View<B>,
) -> Result<()> {
    let nl = q_alls.len();
    if !(1..=12).contains(&nl) || !d.is_multiple_of(4) || d > 8192 || rows == 0 {
        return Err(shape(format!("pass_messages nl={nl} rows={rows} d={d}")));
    }
    const Q_NAMES: [&str; 12] = [
        "q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "q9", "q10", "q11",
    ];
    const TAGS: [&str; 12] = [
        "l1", "l2", "l3", "l4", "l5", "l6", "l7", "l8", "l9", "l10", "l11", "l12",
    ];
    let mut ins = Vec::with_capacity(2 + nl + 5);
    let mut args = Vec::with_capacity(2 + nl + 5);
    ins.push((Elem::F32, false));
    ins.push((Elem::F32, false));
    args.push(Arg::Buf(stack));
    args.push(Arg::Buf(part));
    for &qv in q_alls {
        ins.push((Elem::F32, false));
        args.push(Arg::Buf(qv));
    }
    ins.extend([
        (Elem::U32, true),
        (Elem::U32, true),
        (Elem::U32, true),
        (Elem::F32, true),
        (Elem::F32, true),
    ]);
    args.extend([
        Arg::scalar_u32(nb),
        Arg::scalar_u32(rows),
        Arg::scalar_u32(d),
        Arg::scalar_f32(scale),
        Arg::scalar_f32(rms_eps),
    ]);
    let pipe = kit.mk.pipe(
        "ik_pass_messages",
        Some(TAGS[nl - 1]),
        || {
            let mut input_names = Vec::with_capacity(2 + nl + 5);
            input_names.push("stack");
            input_names.push("part");
            input_names.extend_from_slice(&Q_NAMES[..nl]);
            input_names.extend(["nb", "rows", "d", "scale", "rms_eps"]);
            gpu_rt::KernelDef {
                name: "ik_pass_messages",
                lang: gpu_rt::Lang::Msl,
                header: format!("#define IK_PASS_NL {nl}\n"),
                body: PASS_MESSAGES_BODY.into(),
                inputs: input_names,
                outputs: vec!["m3_all", "mm_all"],
            }
        },
        &[],
        &ins,
        &[Elem::F32, Elem::F32],
    )?;
    kit.mk.launch(
        batch,
        "ik_pass_messages",
        &pipe,
        &args,
        &[m3_all, mm_all],
        [count("pass messages", u64::from(rows) * 512)?, 4, nl as u32],
        [512, 1, 1],
    )?;
    Ok(())
}

/// Fuses all 4 [`tail_advance_batch_path`] launches (`KIn, VIn, AttnOut, MlpOut`) into ONE dispatch.
#[allow(clippy::too_many_arguments)]
pub fn tail_advance_all4_path<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    tails: &[View<B>; 4],
    pending: &[View<B>; 4],
    path: Option<&View<B>>,
    n: u32,
    c_kv: u32,
    c_h: u32,
    k: u32,
    spare: u32,
    visits: u32,
) -> Result<()> {
    if n == 0 || visits == 0 {
        return Ok(());
    }
    if c_kv == 0 || c_h == 0 || !(2..=MAX_CONV_K).contains(&k) || n > spare {
        return Err(shape(format!(
            "tail_advance_all4 of c_kv={c_kv} c_h={c_h} K={k} n={n} spare={spare} V={visits}"
        )));
    }
    let has_path = path.is_some();
    let path_view = path.unwrap_or(&pending[0]);
    TAIL_ADVANCE_ALL4.run(
        kit,
        batch,
        &[("PATH", TemplateValue::Bool(has_path))],
        &[
            Arg::Buf(&pending[0]),
            Arg::Buf(&pending[1]),
            Arg::Buf(&pending[2]),
            Arg::Buf(&pending[3]),
            Arg::Buf(path_view),
            Arg::scalar_u32(c_kv),
            Arg::scalar_u32(c_h),
            Arg::scalar_u32(k),
            Arg::scalar_u32(n),
            Arg::scalar_u32(spare),
            Arg::scalar_u32(visits),
        ],
        &[&tails[0], &tails[1], &tails[2], &tails[3]],
        [c_kv.max(c_h), visits, 4],
        [256, 1, 1],
    )
}
