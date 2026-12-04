//! The drafter's fresh GPU kernels: `conv2tap`, `rope`, `ring_store`, `silu_mul`,
//! `block_attend`, `top_vocab` (`top16_vocab`: per-stretch top k, then a merge) and `edges` (`edge_scores`). Each has
//! its CPU twin in [`crate::twin`] with the same rounding points (notes §8); every one is byte-exact against it except
//! `block_attend`, whose `exp` is within an ulp of the twin's. Linears, norms, gathers and copies are `ops`'.
//!
//! Kernel names start with `ds_`, so a pipeline cache shared with another family never mixes them.

use std::sync::Arc;

use gpu_rt::elem::host;
use gpu_rt::{Arg, Backend, Elem, KernelDef, Lang, PipeCache, TemplateValue, View};
use ops::{Ops, OpsError};

pub type Result<T> = std::result::Result<T, OpsError>;

/// The generic ops and the drafter's own pipeline cache on one backend.
pub struct Kit<B: Backend> {
    pub ops: Arc<Ops<B>>,
    pub mk: Arc<PipeCache<B>>,
    hw_has_nax: bool,
    use_body_nax: bool,
    use_head_nax: bool,
}

impl<B: Backend> Clone for Kit<B> {
    fn clone(&self) -> Self {
        Kit {
            ops: Arc::clone(&self.ops),
            mk: Arc::clone(&self.mk),
            hw_has_nax: self.hw_has_nax,
            use_body_nax: self.use_body_nax,
            use_head_nax: self.use_head_nax,
        }
    }
}

fn parse_apple_arch(name: &str) -> Option<(u32, Option<char>)> {
    let lower = name.to_ascii_lowercase();
    let tail = lower
        .strip_prefix("applegpu_g")
        .or_else(|| lower.strip_prefix('g'))?;
    let digits = tail.chars().take_while(char::is_ascii_digit).count();
    if digits == 0 || tail.len() - digits > 1 {
        return None;
    }
    let generation = tail[..digits].parse().ok()?;
    let letter = tail[digits..].chars().next();
    if letter.is_some_and(|c| !c.is_ascii_alphabetic()) {
        return None;
    }
    Some((generation, letter))
}

fn nax_by_rule(arch: &str, os: (u32, u32, u32)) -> bool {
    let Some((generation, letter)) = parse_apple_arch(arch) else {
        return false;
    };
    let first = if letter == Some('p') { 18 } else { 17 };
    generation >= first && (os.0, os.1) >= (26, 2)
}

fn parse_toggle(val: &str) -> Option<bool> {
    let low = val.trim().to_ascii_lowercase();
    if matches!(low.as_str(), "0" | "false" | "off" | "no" | "simd") {
        Some(false)
    } else if matches!(low.as_str(), "1" | "true" | "on" | "yes" | "nax") {
        Some(true)
    } else {
        None
    }
}

fn env_toggle(key: &str) -> Option<bool> {
    std::env::var(key).ok().and_then(|v| parse_toggle(&v))
}

fn dflash_nax_env_flags() -> (bool, bool) {
    let base = env_toggle("DFLASH_NAX").unwrap_or_else(|| {
        !std::env::var("HIVE_HRNAX_HW")
            .ok()
            .is_some_and(|v| v.trim().eq_ignore_ascii_case("simd"))
    });
    // Body INT8 NAX regressed M=8 draft latency (+0.65 ms vs SIMD); keep SIMD body by default
    // while keeping Head-NAX (64K Q4 draft head, -6% latency, 0-ULP batch invariant) active.
    let body = env_toggle("DFLASH_BODY_NAX").unwrap_or(false);
    let head = env_toggle("DFLASH_HEAD_NAX").unwrap_or(base);
    (body, head)
}

impl<B: Backend> Kit<B> {
    pub fn new(ops: Arc<Ops<B>>) -> Self {
        let mk = Arc::new(PipeCache::new(Arc::clone(ops.backend())));
        let caps = ops.backend().caps();
        let hw_has_nax = nax_by_rule(&caps.arch_name, caps.os_version);
        let (env_body, env_head) = dflash_nax_env_flags();
        Kit {
            ops,
            mk,
            hw_has_nax,
            use_body_nax: hw_has_nax && env_body,
            use_head_nax: hw_has_nax && env_head,
        }
    }

    /// True when the active Metal device supports Apple M5 NAX `matmul2d` matrix units.
    pub fn hw_has_nax(&self) -> bool {
        self.hw_has_nax
    }

    /// True when any DFlash2 Metal 4 NAX kernel (body INT8 or hot Q4 head) is active.
    pub fn has_nax(&self) -> bool {
        self.use_body_nax || self.use_head_nax
    }

    /// True when DFlash2 Metal 4 NAX INT8 body kernels (`matmul_i8_nax` + fused `gate_up_silu_i8_nax`) are active.
    pub fn has_body_nax(&self) -> bool {
        self.use_body_nax
    }

    /// True when the DFlash2 Metal 4 NAX 64K Q4 hot-vocab head (`head_q4_hot_nax`) is active.
    pub fn has_head_nax(&self) -> bool {
        self.use_head_nax
    }

    /// Return a cloned `Kit` with both body and head NAX dispatch enabled (`true`, gated on hardware)
    /// or forced to SIMD fallback (`false`).
    pub fn with_nax(mut self, enabled: bool) -> Self {
        self.use_body_nax = self.hw_has_nax && enabled;
        self.use_head_nax = self.hw_has_nax && enabled;
        self
    }

    /// Return a cloned `Kit` with body INT8 NAX dispatch independently set.
    pub fn with_body_nax(mut self, enabled: bool) -> Self {
        self.use_body_nax = self.hw_has_nax && enabled;
        self
    }

    /// Return a cloned `Kit` with hot Q4 head NAX dispatch independently set.
    pub fn with_head_nax(mut self, enabled: bool) -> Self {
        self.use_head_nax = self.hw_has_nax && enabled;
        self
    }

    pub fn backend(&self) -> &Arc<B> {
        self.ops.backend()
    }

    /// A scratch view of `len` elements leased to `batch`.
    pub fn scratch(&self, batch: &mut B::Batch, elem: Elem, len: u64) -> Result<View<B>> {
        self.ops.scratch(batch, elem, len)
    }

    /// A scratch view leased to `batch` holding `vals` (exact values of `elem`), written now from the host.
    pub fn upload(&self, batch: &mut B::Batch, elem: Elem, vals: &[f32]) -> Result<View<B>> {
        let v = self.scratch(batch, elem, vals.len() as u64)?;
        self.backend()
            .write(&v.buf, v.offset, &host::encode_f32(elem, vals))?;
        Ok(v)
    }

    /// A scratch U32 view leased to `batch` holding `vals`.
    pub fn upload_u32(&self, batch: &mut B::Batch, vals: &[u32]) -> Result<View<B>> {
        let v = self.scratch(batch, Elem::U32, vals.len() as u64)?;
        self.backend()
            .write(&v.buf, v.offset, &host::u32_bytes(vals))?;
        Ok(v)
    }
}

const MPP_HEADER: &str = "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n";
const MPP_FUSED_SILU_HEADER: &str = "#define FUSED_SILU 1\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n";

struct K {
    name: &'static str,
    header: &'static str,
    body: &'static str,
    inputs: &'static [&'static str],
    outputs: &'static [&'static str],
}

impl K {
    fn def(&self) -> KernelDef {
        KernelDef {
            name: self.name,
            lang: Lang::Msl,
            header: self.header.to_string(),
            body: self.body.to_string(),
            inputs: self.inputs.to_vec(),
            outputs: self.outputs.to_vec(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run<B: Backend>(
        &self,
        kit: &Kit<B>,
        batch: &mut B::Batch,
        templates: &[(&'static str, TemplateValue)],
        inputs: &[Arg<'_, B>],
        outputs: &[&View<B>],
        grid: [u32; 3],
        group: [u32; 3],
    ) -> Result<()> {
        let ins: Vec<(Elem, bool)> = inputs
            .iter()
            .map(|a| match a {
                Arg::Buf(v) | Arg::Shaped(v, _) => (v.elem, false),
                Arg::Scalar(e, _) => (*e, true),
            })
            .collect();
        let outs: Vec<Elem> = outputs.iter().map(|v| v.elem).collect();
        let p = kit
            .mk
            .pipe(self.name, None, || self.def(), templates, &ins, &outs)?;
        kit.mk
            .launch(batch, self.name, &p, inputs, outputs, grid, group)?;
        Ok(())
    }
}

const CONV: K = K {
    name: "ds_conv2tap",
    header: "",
    body: include_str!("../msl/conv2tap.metal"),
    inputs: &[
        "x",
        "delta",
        "base",
        "res",
        "rows",
        "slot_rows",
        "hidden",
        "group",
        "side",
    ],
    outputs: &["out"],
};
const ROPE: K = K {
    name: "ds_rope",
    header: "",
    body: include_str!("../msl/rope.metal"),
    inputs: &[
        "x", "cs", "sn", "rows", "heads", "head_dim", "dst_base", "dst_cap",
    ],
    outputs: &["out"],
};
const STORE: K = K {
    name: "ds_ring_store",
    header: "",
    body: include_str!("../msl/ring_store.metal"),
    inputs: &["x", "rows", "width", "dst_base", "dst_cap"],
    outputs: &["out"],
};
const SILU_MUL: K = K {
    name: "ds_silu_mul",
    header: "",
    body: include_str!("../msl/silu_mul.metal"),
    inputs: &["g", "u", "table", "n"],
    outputs: &["out"],
};
const ATTEND: K = K {
    name: "ds_block_attend",
    header: "",
    body: include_str!("../msl/block_attend.metal"),
    inputs: &[
        "q",
        "bk",
        "bv",
        "ring_k",
        "ring_v",
        "q_rows",
        "block_rows",
        "ring_len",
        "ring_pos",
        "ring_phys",
        "ring_cap",
        "anchor",
        "window",
        "heads",
        "kv_heads",
        "scale",
        "rt",
        "nch",
    ],
    outputs: &["out"],
};
const ATTEND_COMBINE: K = K {
    name: "ds_block_attend_combine",
    header: "",
    body: include_str!("../msl/block_attend_combine.metal"),
    inputs: &["part", "nch"],
    outputs: &["out"],
};
const MATMUL_BF16: K = K {
    name: "ds_matmul_bf16",
    header: "",
    body: include_str!("../msl/matmul_bf16.metal"),
    inputs: &["w", "x", "rows"],
    outputs: &["y"],
};
const MATMUL_I8_ROW: K = K {
    name: "ds_matmul_i8_row",
    header: "",
    body: include_str!("../msl/matmul_i8_row.metal"),
    inputs: &["w", "s", "x", "rows"],
    outputs: &["y"],
};
const MATMUL_I8_NAX: K = K {
    name: "ds_matmul_i8_nax",
    header: MPP_HEADER,
    body: include_str!("../msl/matmul_i8_nax.metal"),
    inputs: &["w", "s", "x", "rows"],
    outputs: &["y"],
};
const GATE_UP_SILU_I8_NAX: K = K {
    name: "ds_gate_up_silu_i8_nax",
    header: MPP_FUSED_SILU_HEADER,
    body: include_str!("../msl/matmul_i8_nax.metal"),
    inputs: &["wg", "sg", "wu", "su", "x", "table", "rows"],
    outputs: &["out"],
};
const HEAD_Q4_HOT: K = K {
    name: "ds_head_q4_hot",
    header: "",
    body: include_str!("../msl/head_q4_hot.metal"),
    inputs: &["w", "s", "x", "rows"],
    outputs: &["y"],
};
const HEAD_Q4_HOT_NAX: K = K {
    name: "ds_head_q4_hot_nax",
    header: MPP_HEADER,
    body: include_str!("../msl/head_q4_hot_nax.metal"),
    inputs: &["w", "s", "x", "rows"],
    outputs: &["y"],
};
const REMAP_IDS: K = K {
    name: "ds_remap_ids",
    header: "",
    body: "const uint i = thread_position_in_grid.x;\nif (i < uint(n)) {\n  const uint idx = ids[i];\n  out[i] = (idx < uint(hot_n)) ? hot_ids[idx] : idx;\n}",
    inputs: &["ids", "hot_ids", "n", "hot_n"],
    outputs: &["out"],
};
const TOPK_PART: K = K {
    name: "ds_topk_part",
    header: "",
    body: include_str!("../msl/topk_part.metal"),
    inputs: &["x", "stride", "n", "nparts"],
    outputs: &["ids", "vals"],
};
const TOPK_MERGE: K = K {
    name: "ds_topk_merge",
    header: "",
    body: include_str!("../msl/topk_merge.metal"),
    inputs: &["pids", "pvals", "nparts"],
    outputs: &["ids", "vals"],
};
const EDGES: K = K {
    name: "ds_edges",
    header: "",
    body: include_str!("../msl/edges.metal"),
    inputs: &[
        "cand", "hp", "pred_cb", "succ_cb", "m", "k", "rank", "anchor",
    ],
    outputs: &["out"],
};

fn shape(msg: String) -> OpsError {
    OpsError::Shape(msg)
}

fn count(what: &str, n: u64) -> Result<u32> {
    if n == 0 || n > u64::from(u32::MAX) {
        return Err(shape(format!("{what}: {n} elements")));
    }
    Ok(n as u32)
}

fn exact<B: Backend>(what: &'static str, v: &View<B>, elem: Elem, len: u64) -> Result<()> {
    if v.elem != elem {
        return Err(OpsError::BadType { what, elem: v.elem });
    }
    if v.len != len {
        return Err(OpsError::ViewMismatch {
            what,
            detail: format!("{} elements, want {len}", v.len),
        });
    }
    Ok(())
}

/// A view of at least `len` elements of `elem`.
fn atleast<B: Backend>(what: &'static str, v: &View<B>, elem: Elem, len: u64) -> Result<()> {
    if v.elem != elem {
        return Err(OpsError::BadType { what, elem: v.elem });
    }
    if v.len < len {
        return Err(OpsError::ViewMismatch {
            what,
            detail: format!("{} elements, want at least {len}", v.len),
        });
    }
    Ok(())
}

const G256: [u32; 3] = [256, 1, 1];

/// One side of the two-tap grouped conv over `rows` block rows (notes §4.3), BF16 throughout: `x` `[rows][hidden]`,
/// `delta` the sublayer's kernel projection `[≥ rows][2][2][groups]`, `base` `[2][2][hidden]`. With `res`
/// (`[rows][hidden]`) the residual add follows: `out = BF16(res + conv)`.
#[allow(clippy::too_many_arguments)]
pub fn conv2tap<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    x: &View<B>,
    rows: u32,
    hidden: u32,
    group: u32,
    delta: &View<B>,
    base: &View<B>,
    side: u32,
    res: Option<&View<B>>,
    out: &View<B>,
) -> Result<()> {
    conv2tap_inner(
        kit, batch, x, rows, rows, false, hidden, group, delta, base, side, res, out,
    )
}

/// Batched [`conv2tap`] across `rows / slot_rows` slots concatenated along the row axis: resets
/// the two-tap shift at every `slot_rows` boundary so slots remain strictly isolated.
#[allow(clippy::too_many_arguments)]
pub fn conv2tap_batched<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    x: &View<B>,
    rows: u32,
    slot_rows: u32,
    hidden: u32,
    group: u32,
    delta: &View<B>,
    base: &View<B>,
    side: u32,
    res: Option<&View<B>>,
    out: &View<B>,
) -> Result<()> {
    if slot_rows == 0 || !rows.is_multiple_of(slot_rows) {
        return Err(shape(format!(
            "conv2tap_batched: rows {rows} not a multiple of slot_rows {slot_rows}"
        )));
    }
    let batched = rows > slot_rows;
    conv2tap_inner(
        kit, batch, x, rows, slot_rows, batched, hidden, group, delta, base, side, res, out,
    )
}

#[allow(clippy::too_many_arguments)]
fn conv2tap_inner<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    x: &View<B>,
    rows: u32,
    slot_rows: u32,
    batched: bool,
    hidden: u32,
    group: u32,
    delta: &View<B>,
    base: &View<B>,
    side: u32,
    res: Option<&View<B>>,
    out: &View<B>,
) -> Result<()> {
    if group == 0 || !hidden.is_multiple_of(group) || side > 1 {
        return Err(shape(format!(
            "conv2tap: hidden {hidden}, group {group}, side {side}"
        )));
    }
    let n = u64::from(rows) * u64::from(hidden);
    let groups = u64::from(hidden / group);
    exact("x", x, Elem::BF16, n)?;
    atleast("delta", delta, Elem::BF16, u64::from(rows) * 4 * groups)?;
    exact("base", base, Elem::BF16, 4 * u64::from(hidden))?;
    exact("out", out, Elem::BF16, n)?;
    if let Some(r) = res {
        exact("res", r, Elem::BF16, n)?;
    }
    let total = count("conv2tap", n)?;
    CONV.run(
        kit,
        batch,
        &[
            ("RESID", TemplateValue::Bool(res.is_some())),
            ("BATCHED", TemplateValue::Bool(batched)),
        ],
        &[
            Arg::Buf(x),
            Arg::Buf(delta),
            Arg::Buf(base),
            Arg::Buf(res.unwrap_or(x)),
            Arg::scalar_u32(rows),
            Arg::scalar_u32(slot_rows),
            Arg::scalar_u32(hidden),
            Arg::scalar_u32(group),
            Arg::scalar_u32(side),
        ],
        &[out],
        [total, 1, 1],
        G256,
    )
}

/// NeoX RoPE of `x` BF16 `[rows][heads][head_dim]` with the host's table (`cs`, `sn` FP32 `[rows][head_dim / 2]`); row
/// `r` goes to row `(dst_base + r) % dst_cap` of `out` (`[dst_cap][heads][head_dim]`).
#[allow(clippy::too_many_arguments)]
pub fn rope<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    x: &View<B>,
    rows: u32,
    heads: u32,
    head_dim: u32,
    cs: &View<B>,
    sn: &View<B>,
    dst_base: u32,
    dst_cap: u32,
    out: &View<B>,
) -> Result<()> {
    if !head_dim.is_multiple_of(2) || dst_cap == 0 || rows > dst_cap {
        return Err(shape(format!(
            "rope: head_dim {head_dim}, {rows} rows into {dst_cap}"
        )));
    }
    let w = u64::from(heads) * u64::from(head_dim);
    exact("x", x, Elem::BF16, u64::from(rows) * w)?;
    let half = u64::from(rows) * u64::from(head_dim / 2);
    exact("cs", cs, Elem::F32, half)?;
    exact("sn", sn, Elem::F32, half)?;
    exact("out", out, Elem::BF16, u64::from(dst_cap) * w)?;
    let total = count(
        "rope",
        u64::from(rows) * u64::from(heads) * u64::from(head_dim / 2),
    )?;
    ROPE.run(
        kit,
        batch,
        &[],
        &[
            Arg::Buf(x),
            Arg::Buf(cs),
            Arg::Buf(sn),
            Arg::scalar_u32(rows),
            Arg::scalar_u32(heads),
            Arg::scalar_u32(head_dim),
            Arg::scalar_u32(dst_base),
            Arg::scalar_u32(dst_cap),
        ],
        &[out],
        [total, 1, 1],
        G256,
    )
}

/// A bit copy of `x` BF16 `[rows][width]` into rows `(dst_base + r) % dst_cap` of `out` (`[dst_cap][width]`).
#[allow(clippy::too_many_arguments)]
pub fn ring_store<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    x: &View<B>,
    rows: u32,
    width: u32,
    dst_base: u32,
    dst_cap: u32,
    out: &View<B>,
) -> Result<()> {
    if dst_cap == 0 || rows > dst_cap {
        return Err(shape(format!("ring_store: {rows} rows into {dst_cap}")));
    }
    exact("x", x, Elem::BF16, u64::from(rows) * u64::from(width))?;
    exact(
        "out",
        out,
        Elem::BF16,
        u64::from(dst_cap) * u64::from(width),
    )?;
    let total = count("ring_store", u64::from(rows) * u64::from(width))?;
    STORE.run(
        kit,
        batch,
        &[],
        &[
            Arg::Buf(x),
            Arg::scalar_u32(rows),
            Arg::scalar_u32(width),
            Arg::scalar_u32(dst_base),
            Arg::scalar_u32(dst_cap),
        ],
        &[out],
        [total, 1, 1],
        G256,
    )
}

/// `out = BF16(silu_bf16(g) · u)`, elementwise, BF16 (ops' `silu_bf16`, then one product).
pub fn silu_mul<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &View<B>,
    u: &View<B>,
    out: &View<B>,
) -> Result<()> {
    let n = g.len;
    exact("g", g, Elem::BF16, n)?;
    exact("u", u, Elem::BF16, n)?;
    exact("out", out, Elem::BF16, n)?;
    let total = count("silu_mul", n)?;
    SILU_MUL.run(
        kit,
        batch,
        &[],
        &[
            Arg::Buf(g),
            Arg::Buf(u),
            Arg::Buf(kit.ops.sigmoid_table()),
            Arg::scalar_u32(total),
        ],
        &[out],
        [total, 1, 1],
        G256,
    )
}

/// The ring's side of one layer's block attention: its K and V (`[cap][kv_width]` BF16) and the run it holds.
pub struct RingKeys<'a, B: Backend> {
    pub k: &'a View<B>,
    pub v: &'a View<B>,
    pub cap: u32,
    /// Absolute position of the oldest row held.
    pub base: u64,
    /// Rows held (0: the block attends to itself only).
    pub len: u32,
}

/// The attention heads, window, and causality of the block.
#[derive(Clone, Copy, Debug)]
pub struct Heads {
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    pub window: u32,
    pub is_causal: bool,
}

/// The most keys one query reads (the kernel's threadgroup holds its scores).
pub const ATTEND_MAX_KEYS: u32 = 4096;

/// Block attention (notes §4.4): `q` `[q_rows][heads][head_dim]` (rows 0..q_rows of the block, row `t` at position
/// `anchor + t`), the block's `k`, `v` `[block_rows][kv_heads][head_dim]`, the ring's visible rows, all BF16;
/// `out` `[q_rows][heads][head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn block_attend<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    q: &View<B>,
    q_rows: u32,
    bk: &View<B>,
    bv: &View<B>,
    block_rows: u32,
    ring: Option<RingKeys<'_, B>>,
    anchor: u64,
    h: Heads,
    out: &View<B>,
) -> Result<()> {
    if h.kv_heads == 0 || !h.heads.is_multiple_of(h.kv_heads) || q_rows == 0 || q_rows > block_rows
    {
        return Err(shape(format!(
            "block_attend: {} heads over {} kv heads, {q_rows} of {block_rows} rows",
            h.heads, h.kv_heads
        )));
    }
    let qw = u64::from(h.heads) * u64::from(h.head_dim);
    let kvw = u64::from(h.kv_heads) * u64::from(h.head_dim);
    exact("q", q, Elem::BF16, u64::from(q_rows) * qw)?;
    exact("bk", bk, Elem::BF16, u64::from(block_rows) * kvw)?;
    exact("bv", bv, Elem::BF16, u64::from(block_rows) * kvw)?;
    exact("out", out, Elem::BF16, u64::from(q_rows) * qw)?;
    let (rk, rv, len, pos, phys, cap) = match &ring {
        Some(r) => {
            exact("ring_k", r.k, Elem::BF16, u64::from(r.cap) * kvw)?;
            exact("ring_v", r.v, Elem::BF16, u64::from(r.cap) * kvw)?;
            if r.len > r.cap || r.base + u64::from(r.len) != anchor {
                return Err(shape(format!(
                    "block_attend: ring [{}, +{}) of {} does not end at the anchor {anchor}",
                    r.base, r.len, r.cap
                )));
            }
            (r.k, r.v, r.len, r.base, (r.base % u64::from(r.cap)), r.cap)
        }
        None => (bk, bv, 0, 0, 0, 1),
    };
    if len + block_rows > ATTEND_MAX_KEYS {
        return Err(shape(format!(
            "block_attend: {len} ring + {block_rows} block keys > {ATTEND_MAX_KEYS}"
        )));
    }
    let last = anchor + u64::from(block_rows);
    if last > u64::from(u32::MAX) {
        return Err(shape(format!("block_attend: position {last}")));
    }
    let scale = (1.0f64 / f64::from(h.head_dim).sqrt()) as f32;
    let grp = h.heads / h.kv_heads;
    let rt = q_rows.min((16 / grp).max(1)).max(1);
    let ntiles = q_rows.div_ceil(rt);
    let tg = rt * grp * 32;
    let total_keys = len + block_rows;
    let nch = total_keys.div_ceil(256).max(1);
    let single = nch == 1;
    let args = [
        Arg::Buf(q),
        Arg::Buf(bk),
        Arg::Buf(bv),
        Arg::Buf(rk),
        Arg::Buf(rv),
        Arg::scalar_u32(q_rows),
        Arg::scalar_u32(block_rows),
        Arg::scalar_u32(len),
        Arg::scalar_u32(pos as u32),
        Arg::scalar_u32(phys as u32),
        Arg::scalar_u32(cap),
        Arg::scalar_u32(anchor as u32),
        Arg::scalar_u32(h.window),
        Arg::scalar_u32(h.heads),
        Arg::scalar_u32(h.kv_heads),
        Arg::scalar_f32(scale),
        Arg::scalar_u32(rt),
        Arg::scalar_u32(nch),
    ];
    let tpl = [
        ("HD", TemplateValue::Int(h.head_dim as i32)),
        ("SINGLE", TemplateValue::Bool(single)),
        ("CAUSAL", TemplateValue::Bool(h.is_causal)),
        (
            "OutT",
            TemplateValue::Type(if single { Elem::BF16 } else { Elem::F32 }),
        ),
    ];
    if single {
        return ATTEND.run(
            kit,
            batch,
            &tpl,
            &args,
            &[out],
            [
                count(
                    "block_attend",
                    u64::from(ntiles) * u64::from(h.kv_heads) * u64::from(tg),
                )?,
                1,
                1,
            ],
            [tg, 1, 1],
        );
    }
    let plen =
        u64::from(q_rows) * u64::from(h.heads) * u64::from(nch) * (u64::from(h.head_dim) + 2);
    let part = kit.scratch(batch, Elem::F32, plen)?;
    ATTEND.run(
        kit,
        batch,
        &tpl,
        &args,
        &[&part],
        [
            count(
                "block_attend",
                u64::from(ntiles) * u64::from(h.kv_heads) * u64::from(tg),
            )?,
            nch,
            1,
        ],
        [tg, 1, 1],
    )?;
    ATTEND_COMBINE.run(
        kit,
        batch,
        &[("HD", TemplateValue::Int(h.head_dim as i32))],
        &[Arg::Buf(&part), Arg::scalar_u32(nch)],
        &[out],
        [
            count(
                "block_attend_combine",
                u64::from(q_rows) * u64::from(h.heads) * 32,
            )?,
            1,
            1,
        ],
        [32, 1, 1],
    )
}

/// Fast 4-wide vectorized BF16 matmul for DFlash2 small-row decode/append (`rows <= 16`, `in_features % 128 == 0`),
/// falling back to `ops.matmul` for other shapes (preserving exact `ops::cpu::matmul` bytes for large appends).
pub fn matmul_bf16<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    w: &ops::PlainWeight<B>,
    x: &View<B>,
    rows: u32,
    y: &View<B>,
) -> Result<()> {
    if w.groups != 1
        || w.w.elem != Elem::BF16
        || x.elem != Elem::BF16
        || y.elem != Elem::BF16
        || !w.in_features.is_multiple_of(128)
        || rows == 0
        || rows > 16
    {
        return kit.ops.matmul(batch, w, x, rows, y);
    }
    let tr = if rows <= 8 { rows } else { 16 };
    let tiles_o = w.out_features.div_ceil(4);
    let gx = count("ds_matmul_bf16", u64::from(tiles_o) * 32)?;
    let gy = rows.div_ceil(tr);
    let grp_x = 128u32.min(gx);
    MATMUL_BF16.run(
        kit,
        batch,
        &[
            ("OUT", TemplateValue::Int(w.out_features as i32)),
            ("IN", TemplateValue::Int(w.in_features as i32)),
            ("TR", TemplateValue::Int(tr as i32)),
        ],
        &[Arg::Buf(&w.w), Arg::Buf(x), Arg::scalar_u32(rows)],
        &[y],
        [gx, gy, 1],
        [grp_x, 1, 1],
    )
}

/// Per-row symmetric INT8 matmul for DFlash2 (`w`: `U8` signed `int8_t [out, in]`, `s`: `F16 [out]`,
/// `x`: `BF16 [rows, in]`, `y`: `BF16 [rows, out]`). Dispatches uniformly to Metal 4 NAX `matmul2d`
/// when `kit.has_body_nax()`, else uses the SIMD row kernel.
#[allow(clippy::too_many_arguments)]
pub fn matmul_i8_row<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    w: &View<B>,
    s: &View<B>,
    out_features: u32,
    in_features: u32,
    x: &View<B>,
    rows: u32,
    y: &View<B>,
) -> Result<()> {
    if kit.has_body_nax() {
        matmul_i8_row_nax(kit, batch, w, s, out_features, in_features, x, rows, y)
    } else {
        matmul_i8_row_simd(kit, batch, w, s, out_features, in_features, x, rows, y)
    }
}

/// SIMD per-row symmetric INT8 matmul (`ds_matmul_i8_row`). Supports arbitrary `rows >= 1` via `grid.y`.
#[allow(clippy::too_many_arguments)]
pub fn matmul_i8_row_simd<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    w: &View<B>,
    s: &View<B>,
    out_features: u32,
    in_features: u32,
    x: &View<B>,
    rows: u32,
    y: &View<B>,
) -> Result<()> {
    if rows == 0 || out_features == 0 || in_features == 0 {
        return Err(shape(format!(
            "matmul_i8_row: rows {rows}, out {out_features}, in {in_features}"
        )));
    }
    exact(
        "w",
        w,
        Elem::U8,
        u64::from(out_features) * u64::from(in_features),
    )?;
    exact("s", s, Elem::F16, u64::from(out_features))?;
    exact("x", x, Elem::BF16, u64::from(rows) * u64::from(in_features))?;
    exact(
        "y",
        y,
        Elem::BF16,
        u64::from(rows) * u64::from(out_features),
    )?;
    let tr = rows.min(8);
    let tiles_o = out_features.div_ceil(4);
    let gx = count("ds_matmul_i8_row", u64::from(tiles_o) * 32)?;
    let gy = rows.div_ceil(tr);
    let grp_x = 128u32.min(gx);
    MATMUL_I8_ROW.run(
        kit,
        batch,
        &[
            ("OUT", TemplateValue::Int(out_features as i32)),
            ("IN", TemplateValue::Int(in_features as i32)),
            ("TR", TemplateValue::Int(tr as i32)),
        ],
        &[Arg::Buf(w), Arg::Buf(s), Arg::Buf(x), Arg::scalar_u32(rows)],
        &[y],
        [gx, gy, 1],
        [grp_x, 1, 1],
    )
}

/// Metal 4 NAX `matmul2d` per-row symmetric INT8 matmul (`ds_matmul_i8_nax`, `TM=8/16, TN=64, NSG=2`).
#[allow(clippy::too_many_arguments)]
pub fn matmul_i8_row_nax<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    w: &View<B>,
    s: &View<B>,
    out_features: u32,
    in_features: u32,
    x: &View<B>,
    rows: u32,
    y: &View<B>,
) -> Result<()> {
    if rows == 0 || out_features == 0 || in_features == 0 {
        return Err(shape(format!(
            "matmul_i8_row_nax: rows {rows}, out {out_features}, in {in_features}"
        )));
    }
    exact(
        "w",
        w,
        Elem::U8,
        u64::from(out_features) * u64::from(in_features),
    )?;
    exact("s", s, Elem::F16, u64::from(out_features))?;
    exact("x", x, Elem::BF16, u64::from(rows) * u64::from(in_features))?;
    exact(
        "y",
        y,
        Elem::BF16,
        u64::from(rows) * u64::from(out_features),
    )?;
    let tm: u32 = if rows <= 8 { 8 } else { 16 };
    let tn: u32 = 64;
    let nsg: u32 = 2;
    let tg = nsg * 32;
    let gx = count(
        "ds_matmul_i8_nax",
        u64::from(out_features.div_ceil(tn)) * u64::from(tg),
    )?;
    let gy = rows.div_ceil(tm);
    MATMUL_I8_NAX.run(
        kit,
        batch,
        &[
            ("OUT", TemplateValue::Int(out_features as i32)),
            ("IN", TemplateValue::Int(in_features as i32)),
            ("TM", TemplateValue::Int(tm as i32)),
            ("TN", TemplateValue::Int(tn as i32)),
            ("NSG", TemplateValue::Int(nsg as i32)),
        ],
        &[Arg::Buf(w), Arg::Buf(s), Arg::Buf(x), Arg::scalar_u32(rows)],
        &[y],
        [gx, gy, 1],
        [tg, 1, 1],
    )
}

/// Fused Metal 4 NAX `gate + up + silu_mul` for INT8 DFlash2 MLP (`rows >= 4`), 0-ULP identical
/// to two `matmul_i8_row_nax` launches followed by `silu_mul`.
#[allow(clippy::too_many_arguments)]
pub fn gate_up_silu_i8_nax<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    wg: &View<B>,
    sg: &View<B>,
    wu: &View<B>,
    su: &View<B>,
    out_features: u32,
    in_features: u32,
    x: &View<B>,
    rows: u32,
    out: &View<B>,
) -> Result<()> {
    if rows == 0 || out_features == 0 || in_features == 0 {
        return Err(shape(format!(
            "gate_up_silu_i8_nax: rows {rows}, out {out_features}, in {in_features}"
        )));
    }
    let w_len = u64::from(out_features) * u64::from(in_features);
    exact("wg", wg, Elem::U8, w_len)?;
    exact("sg", sg, Elem::F16, u64::from(out_features))?;
    exact("wu", wu, Elem::U8, w_len)?;
    exact("su", su, Elem::F16, u64::from(out_features))?;
    exact("x", x, Elem::BF16, u64::from(rows) * u64::from(in_features))?;
    exact(
        "out",
        out,
        Elem::BF16,
        u64::from(rows) * u64::from(out_features),
    )?;
    let tm: u32 = if rows <= 8 { 8 } else { 16 };
    let tn: u32 = 64;
    let nsg: u32 = 2;
    let tg = nsg * 32;
    let gx = count(
        "ds_gate_up_silu_i8_nax",
        u64::from(out_features.div_ceil(tn)) * u64::from(tg),
    )?;
    let gy = rows.div_ceil(tm);
    GATE_UP_SILU_I8_NAX.run(
        kit,
        batch,
        &[
            ("OUT", TemplateValue::Int(out_features as i32)),
            ("IN", TemplateValue::Int(in_features as i32)),
            ("TM", TemplateValue::Int(tm as i32)),
            ("TN", TemplateValue::Int(tn as i32)),
            ("NSG", TemplateValue::Int(nsg as i32)),
        ],
        &[
            Arg::Buf(wg),
            Arg::Buf(sg),
            Arg::Buf(wu),
            Arg::Buf(su),
            Arg::Buf(x),
            Arg::Buf(kit.ops.sigmoid_table()),
            Arg::scalar_u32(rows),
        ],
        &[out],
        [gx, gy, 1],
        [tg, 1, 1],
    )
}

/// Per-row mid-riser Q4 hot-vocab draft head (`w`: `U8 [hot_n, in/2]`, `s`: `F16 [hot_n]`,
/// `x`: `F16` pre-rotated or `BF16` plain `[rows, in]`, `y`: `F32 [rows, hot_n]`). Dispatches
/// uniformly to Metal 4 NAX `matmul2d` when `kit.has_head_nax()`, else uses the SIMD row kernel.
#[allow(clippy::too_many_arguments)]
pub fn head_q4_hot<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    w: &View<B>,
    s: &View<B>,
    hot_n: u32,
    in_features: u32,
    x: &View<B>,
    rows: u32,
    y: &View<B>,
) -> Result<()> {
    if kit.has_head_nax() {
        head_q4_hot_nax(kit, batch, w, s, hot_n, in_features, x, rows, y)
    } else {
        head_q4_hot_simd(kit, batch, w, s, hot_n, in_features, x, rows, y)
    }
}

/// SIMD per-row mid-riser Q4 hot-vocab draft head (`ds_head_q4_hot`).
#[allow(clippy::too_many_arguments)]
pub fn head_q4_hot_simd<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    w: &View<B>,
    s: &View<B>,
    hot_n: u32,
    in_features: u32,
    x: &View<B>,
    rows: u32,
    y: &View<B>,
) -> Result<()> {
    if rows == 0 || hot_n == 0 || in_features == 0 || !in_features.is_multiple_of(2) {
        return Err(shape(format!(
            "head_q4_hot: rows {rows}, hot_n {hot_n}, in {in_features}"
        )));
    }
    if x.elem != Elem::F16 && x.elem != Elem::BF16 {
        return Err(OpsError::BadType {
            what: "x",
            elem: x.elem,
        });
    }
    exact(
        "w",
        w,
        Elem::U8,
        u64::from(hot_n) * u64::from(in_features / 2),
    )?;
    exact("s", s, Elem::F16, u64::from(hot_n))?;
    exact("x", x, x.elem, u64::from(rows) * u64::from(in_features))?;
    exact("y", y, Elem::F32, u64::from(rows) * u64::from(hot_n))?;
    let tr = rows.min(8);
    let tiles_o = hot_n.div_ceil(4);
    let gx = count("ds_head_q4_hot", u64::from(tiles_o) * 32)?;
    let gy = rows.div_ceil(tr);
    let grp_x = 128u32.min(gx);
    HEAD_Q4_HOT.run(
        kit,
        batch,
        &[
            ("OUT", TemplateValue::Int(hot_n as i32)),
            ("IN", TemplateValue::Int(in_features as i32)),
            ("TR", TemplateValue::Int(tr as i32)),
            ("InT", TemplateValue::Type(x.elem)),
        ],
        &[Arg::Buf(w), Arg::Buf(s), Arg::Buf(x), Arg::scalar_u32(rows)],
        &[y],
        [gx, gy, 1],
        [grp_x, 1, 1],
    )
}

/// Metal 4 NAX `matmul2d` per-row mid-riser Q4 hot-vocab draft head (`ds_head_q4_hot_nax`,
/// `TM=8/16, TN=64, NSG=2`).
#[allow(clippy::too_many_arguments)]
pub fn head_q4_hot_nax<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    w: &View<B>,
    s: &View<B>,
    hot_n: u32,
    in_features: u32,
    x: &View<B>,
    rows: u32,
    y: &View<B>,
) -> Result<()> {
    if rows == 0 || hot_n == 0 || in_features == 0 || !in_features.is_multiple_of(2) {
        return Err(shape(format!(
            "head_q4_hot_nax: rows {rows}, hot_n {hot_n}, in {in_features}"
        )));
    }
    if x.elem != Elem::F16 && x.elem != Elem::BF16 {
        return Err(OpsError::BadType {
            what: "x",
            elem: x.elem,
        });
    }
    exact(
        "w",
        w,
        Elem::U8,
        u64::from(hot_n) * u64::from(in_features / 2),
    )?;
    exact("s", s, Elem::F16, u64::from(hot_n))?;
    exact("x", x, x.elem, u64::from(rows) * u64::from(in_features))?;
    exact("y", y, Elem::F32, u64::from(rows) * u64::from(hot_n))?;
    let tm: u32 = if rows <= 8 { 8 } else { 16 };
    let tn: u32 = 64;
    let nsg: u32 = 2;
    let tg = nsg * 32;
    let gx = count(
        "ds_head_q4_hot_nax",
        u64::from(hot_n.div_ceil(tn)) * u64::from(tg),
    )?;
    let gy = rows.div_ceil(tm);
    HEAD_Q4_HOT_NAX.run(
        kit,
        batch,
        &[
            ("OUT", TemplateValue::Int(hot_n as i32)),
            ("IN", TemplateValue::Int(in_features as i32)),
            ("TM", TemplateValue::Int(tm as i32)),
            ("TN", TemplateValue::Int(tn as i32)),
            ("NSG", TemplateValue::Int(nsg as i32)),
            ("InT", TemplateValue::Type(x.elem)),
        ],
        &[Arg::Buf(w), Arg::Buf(s), Arg::Buf(x), Arg::scalar_u32(rows)],
        &[y],
        [gx, gy, 1],
        [tg, 1, 1],
    )
}

/// Remaps `n` candidate indices in `ids` (`0..hot_n`) through `hot_ids` (`U32 [hot_n]`) into `out`.
pub fn remap_ids<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    ids: &View<B>,
    hot_ids: &View<B>,
    n: u32,
    hot_n: u32,
    out: &View<B>,
) -> Result<()> {
    if n == 0 || hot_n == 0 {
        return Err(shape(format!("remap_ids: n {n}, hot_n {hot_n}")));
    }
    exact("ids", ids, Elem::U32, u64::from(n))?;
    exact("hot_ids", hot_ids, Elem::U32, u64::from(hot_n))?;
    exact("out", out, Elem::U32, u64::from(n))?;
    REMAP_IDS.run(
        kit,
        batch,
        &[],
        &[
            Arg::Buf(ids),
            Arg::Buf(hot_ids),
            Arg::scalar_u32(n),
            Arg::scalar_u32(hot_n),
        ],
        &[out],
        [n, 1, 1],
        [64u32.min(n), 1, 1],
    )
}

/// Values one stage-1 group of [`top_vocab`] reads.
pub const TOP_STRETCH: u32 = 4096;
/// The largest k of [`top_vocab`].
pub const TOP_MAX_K: u32 = 16;
/// The largest row [`top_vocab`] takes (the merge's threadgroup holds parts × k ≤ 2048 entries).
pub const TOP_MAX_N: u32 = TOP_STRETCH * (2048 / TOP_MAX_K);

/// `top16_vocab`: per row of `x` FP32 `[rows][n]` the `k` best by (order key descending, index ascending) — ops'
/// `topk_small` order at any `n` up to [`TOP_MAX_N`]: `ids` U32 and `vals` FP32 `[rows][k]`, best first.
#[allow(clippy::too_many_arguments)]
pub fn top_vocab<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    x: &View<B>,
    rows: u32,
    n: u32,
    k: u32,
    ids: &View<B>,
    vals: &View<B>,
) -> Result<()> {
    top_vocab_strided(kit, batch, x, rows, n, n, k, ids, vals)
}

/// Strided [`top_vocab`]: `x` is FP32 `[rows][stride]` (`stride >= n`), scanning only columns `0..n` so padded
/// target heads (`head_out > valid_vocab`) never need an intermediate `slice_cols` copy.
#[allow(clippy::too_many_arguments)]
pub fn top_vocab_strided<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    x: &View<B>,
    rows: u32,
    stride: u32,
    n: u32,
    k: u32,
    ids: &View<B>,
    vals: &View<B>,
) -> Result<()> {
    if rows == 0 || k == 0 || k > TOP_MAX_K || k > n || n > TOP_MAX_N || stride < n {
        return Err(shape(format!(
            "top_vocab: {rows} rows of {n} (stride {stride}), k {k} (k ≤ {TOP_MAX_K}, k ≤ n ≤ {TOP_MAX_N}, stride ≥ n)"
        )));
    }
    exact("x", x, Elem::F32, u64::from(rows) * u64::from(stride))?;
    exact("ids", ids, Elem::U32, u64::from(rows) * u64::from(k))?;
    exact("vals", vals, Elem::F32, u64::from(rows) * u64::from(k))?;
    let parts = n.div_ceil(TOP_STRETCH);
    let pn = u64::from(rows) * u64::from(parts) * u64::from(k);
    let pids = kit.scratch(batch, Elem::U32, pn)?;
    let pvals = kit.scratch(batch, Elem::F32, pn)?;
    let kt = [("K", TemplateValue::Int(k as i32))];
    TOPK_PART.run(
        kit,
        batch,
        &kt,
        &[
            Arg::Buf(x),
            Arg::scalar_u32(stride),
            Arg::scalar_u32(n),
            Arg::scalar_u32(parts),
        ],
        &[&pids, &pvals],
        [128 * parts, rows, 1],
        [128, 1, 1],
    )?;
    TOPK_MERGE.run(
        kit,
        batch,
        &kt,
        &[Arg::Buf(&pids), Arg::Buf(&pvals), Arg::scalar_u32(parts)],
        &[ids, vals],
        [256 * rows, 1, 1],
        G256,
    )
}

/// The selector's lattice edges (notes §4.8): `cand` U32 `[m][k]`, `hp` BF16 `[m][rank]`, the two codebooks BF16
/// `[vocab][rank]`; `out` FP32 `[m][k predecessors][k candidates]`, slot 0's predecessor being `anchor`.
#[allow(clippy::too_many_arguments)]
pub fn edges<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    cand: &View<B>,
    hp: &View<B>,
    m: u32,
    k: u32,
    rank: u32,
    anchor: u32,
    pred_cb: &View<B>,
    succ_cb: &View<B>,
    out: &View<B>,
) -> Result<()> {
    if m == 0 || k == 0 || rank == 0 {
        return Err(shape(format!("edges: m {m}, k {k}, rank {rank}")));
    }
    exact("cand", cand, Elem::U32, u64::from(m) * u64::from(k))?;
    exact("hp", hp, Elem::BF16, u64::from(m) * u64::from(rank))?;
    if pred_cb.elem != Elem::BF16 || succ_cb.elem != Elem::BF16 || pred_cb.len != succ_cb.len {
        return Err(shape("edges: the codebooks differ".into()));
    }
    if !pred_cb.len.is_multiple_of(u64::from(rank))
        || pred_cb.len / u64::from(rank) <= u64::from(anchor)
    {
        return Err(shape(format!("edges: anchor {anchor} past the codebook")));
    }
    exact(
        "out",
        out,
        Elem::F32,
        u64::from(m) * u64::from(k) * u64::from(k),
    )?;
    let total = count("edges", u64::from(m) * u64::from(k) * u64::from(k))?;
    EDGES.run(
        kit,
        batch,
        &[],
        &[
            Arg::Buf(cand),
            Arg::Buf(hp),
            Arg::Buf(pred_cb),
            Arg::Buf(succ_cb),
            Arg::scalar_u32(m),
            Arg::scalar_u32(k),
            Arg::scalar_u32(rank),
            Arg::scalar_u32(anchor),
        ],
        &[out],
        [total, 1, 1],
        G256,
    )
}

/// The host's RoPE table for `rows` positions from `pos`: `cos`, `sin` FP32 `[rows][head_dim / 2]`, each entry the
/// twin's (`twin::math::rope_table`), as scratch views of `batch`.
pub fn rope_tables<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    theta: f64,
    head_dim: usize,
    pos: u64,
    rows: usize,
) -> Result<(View<B>, View<B>)> {
    rope_tables_batch(kit, batch, theta, head_dim, &[(pos, rows)])
}

/// Concatenated RoPE tables across `(pos, rows)` segments: `cos`, `sin` FP32
/// `[sum(rows)][head_dim / 2]`, as scratch views of `batch`.
pub fn rope_tables_batch<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    theta: f64,
    head_dim: usize,
    segments: &[(u64, usize)],
) -> Result<(View<B>, View<B>)> {
    let total_rows: usize = segments.iter().map(|&(_, r)| r).sum();
    let mut c = Vec::with_capacity(total_rows * head_dim / 2);
    let mut s = Vec::with_capacity(total_rows * head_dim / 2);
    for &(pos, rows) in segments {
        for r in 0..rows {
            let (tc, ts) = crate::twin::math::rope_table(theta, head_dim, pos + r as u64);
            c.extend(tc);
            s.extend(ts);
        }
    }
    Ok((
        kit.upload(batch, Elem::F32, &c)?,
        kit.upload(batch, Elem::F32, &s)?,
    ))
}
