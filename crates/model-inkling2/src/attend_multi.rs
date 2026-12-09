//! Multi-slot batched NAX v2 & packed-SIMD decode/tree attention for Inkling 2 (Track T1).
//!
//! Replaces the per-slot attention loop in [`crate::layer`] on Apple M5 NAX (`HwClass::Nax`,
//! `hd == 128`, `dr <= 16`) with single-launch multi-slot kernels that stay strictly inside
//! Metal's 31-buffer argument limit by packing all launch and per-lane metadata into one `U32`
//! buffer (`meta`) and optional packed `tree_meta` buffer:
//!
//! - **BF16/F16 sliding & full visits (`FLOAT_SLOTS_PER_LAUNCH = 8`):**
//!   `6` (or `7` with tree) fixed + `8 × 2` (`ks, vs`) + `1` output = `23` (`24`) `<= 31` buffers.
//!   Executes Ferro's exact packed-butterfly FP32 SIMD arithmetic (`attn_decode_simd`), covering
//!   `C = 1..=8` in 1 launch across all 40 sliding visits.
//! - **Q8 full visits (`window == 0`, `QG == 128`, `Q8_SLOTS_PER_LAUNCH = 5`):**
//!   `6` (or `7` with tree) fixed + `5 × 4` (`ks, vs, ksc, vsc`) + `1` output = `27` (`28`) `<= 31`
//!   buffers. Packs all lanes' `Q` in one `ik_attn_nax2_q8_qpack_multi` launch and executes
//!   Ferro's exact cooperative native-`int8_t` NAX v2 `matmul2d` arithmetic.
//! - **Multi-slot combine (`ik_attn_combine_multi` / `ik_attn_combine_hfull_multi`):**
//!   Folds all multi-chunk lanes in ONE launch, matching per-slot `NSG = 1` (`nch < 64`),
//!   `NSG = 8` (`nch >= 64`), Q8 `nch == 1` `exp2` sink, and fused HR-NAX `hfull` rotation at
//!   strict **0-ULP byte-identity**.
//! - **Per-lane adaptive chunking (T3):** each lane carries its own `chunk` (`128` or
//!   `512/1024/2048/4096`) in `meta`, so slots from different adaptive context tiers share one
//!   launch with 0-ULP parity.
//! - **Heterogeneous occupancy guard:** narrow slots (`rows <= 8` for BF16/F16; `rows * G <= 24`
//!   for Q8 coop) are partitioned separately from wide slots (`9..=16` rows / `rows * G > 24`) so
//!   one wide slot never halves occupancy for narrow slots.

use gpu_rt::elem::host;
use gpu_rt::{Arg, Backend, Elem, TemplateValue, View};

use crate::attend::{
    self, AttnIn, COMMON, DSIMD_HDR, DSIMD_HDR_TREE, Geometry, KvSrc, MAX_DECODE_ROWS,
    NAX2_HDR_Q8_COOP, NAX2_HDR_Q8_COOP_TREE, NAX2_PACK_HDR, can_combine_hfull_for_store,
    chunk_for_context, decode_simd_rt_sg, decode_visible_keys, nax2_q8_coop_tile,
};
use crate::gpu::{K, Kit, Result, count, exact, float, int, shape, ty};
use crate::tree::TreeRun;

/// Maximum BF16/F16 lanes per multi-slot attention launch (`7 + 8 * 2 + 1 = 24 <= 31` buffers).
pub const FLOAT_SLOTS_PER_LAUNCH: usize = 8;

/// Maximum Q8 (`QG == 128`) lanes per multi-slot attention launch (`7 + 5 * 4 + 1 = 28 <= 31` buffers).
pub const Q8_SLOTS_PER_LAUNCH: usize = 5;

/// Fixed per-lane stride (`u32` words) in the packed `tree_meta` buffer:
/// `depths[16] + leaf_masks[16] + path_nodes[256] + path_max_depth[16]`.
const TREE_META_STRIDE: usize = 304;

/// Header (`8`) + per-lane descriptor (`16` words/lane) in `meta`.
const META_HEADER_WORDS: usize = 8;
const META_LANE_WORDS: usize = 16;

const NAX2_Q8_QPACK_MULTI_BODY: &str = "\
const uint idx4 = thread_position_in_grid.x;\n\
const uint lane_idx = thread_position_in_grid.y;\n\
const uint n_lanes = meta[5];\n\
if (lane_idx >= n_lanes) return;\n\
const uint hq_u = meta[0];\n\
const uint hkv_u = meta[1];\n\
const float scale_f = as_type<float>(meta[4]);\n\
const uint mbase = 8u + (lane_idx << 4u);\n\
const uint rows_u = meta[mbase + 1u];\n\
const uint row_off_u = meta[mbase + 2u];\n\
const uint q_pack_off_128 = meta[mbase + 3u];\n\
const uint m_pad_u = meta[mbase + 4u];\n\
const uint total4 = hkv_u * m_pad_u * 32u;\n\
if (idx4 >= total4) return;\n\
const uint d4 = (idx4 & 31u) * 4u;\n\
const uint km = idx4 >> 5u;\n\
const uint m = km % m_pad_u;\n\
const uint kvh = km / m_pad_u;\n\
const uint G = hq_u / hkv_u;\n\
const uint row = m / G;\n\
const uint h_in_g = m - row * G;\n\
const size_t lane_base = size_t(q_pack_off_128) * 128u;\n\
const size_t dst = lane_base + (size_t(kvh) * size_t(m_pad_u) + size_t(m)) * 128u + d4;\n\
if constexpr (Q_SPLIT) {\n\
  half4 qh = half4(0.0h);\n\
  half4 ql = half4(0.0h);\n\
  if (row < rows_u) {\n\
    const uint h = kvh * G + h_in_g;\n\
    const size_t qo = (size_t(row_off_u + row) * hq_u + h) * 128u + d4;\n\
    const vec<QT, 4> qv = *(const device vec<QT, 4>*)(q + qo);\n\
    const float4 qf = float4(float(qv.x), float(qv.y), float(qv.z), float(qv.w)) * scale_f;\n\
    qh = half4(qf);\n\
    const float4 qhf = float4(qh);\n\
    ql = half4(metal::select(qf - qhf, float4(0.0f), !metal::isfinite(qhf)));\n\
  }\n\
  const size_t plane = size_t(hkv_u) * size_t(m_pad_u) * 128u;\n\
  *(device half4*)(q_pack + dst) = qh;\n\
  *(device half4*)(q_pack + plane + dst) = ql;\n\
} else {\n\
  half4 qh = half4(0.0h);\n\
  if (row < rows_u) {\n\
    const uint h = kvh * G + h_in_g;\n\
    const size_t qo = (size_t(row_off_u + row) * hq_u + h) * 128u + d4;\n\
    const vec<QT, 4> qv = *(const device vec<QT, 4>*)(q + qo);\n\
    qh = half4(half(qv.x), half(qv.y), half(qv.z), half(qv.w));\n\
  }\n\
  *(device half4*)(q_pack + dst) = qh;\n\
}\n";

const NAX2_Q8_QPACK_MULTI: K = K {
    name: "ik_attn_nax2_q8_qpack_multi",
    header: NAX2_PACK_HDR,
    body: NAX2_Q8_QPACK_MULTI_BODY,
    inputs: &["q", "meta"],
    outputs: &["q_pack"],
};

const NAX2_PART_Q8_COOP_MULTI: K = K {
    name: "ik_attn_nax2_part_q8_coop_multi",
    header: NAX2_HDR_Q8_COOP,
    body: include_str!("../msl/attn_nax_v2_multi.metal"),
    inputs: &[
        "q_pack", "r", "relp", "sink", "gate", "meta", "ks0", "vs0", "ksc0", "vsc0", "ks1", "vs1",
        "ksc1", "vsc1", "ks2", "vs2", "ksc2", "vsc2", "ks3", "vs3", "ksc3", "vsc3", "ks4", "vs4",
        "ksc4", "vsc4",
    ],
    outputs: &["part"],
};

const NAX2_PART_Q8_COOP_MULTI_TREE: K = K {
    name: "ik_attn_nax2_part_q8_coop_multi_tree",
    header: NAX2_HDR_Q8_COOP_TREE,
    body: include_str!("../msl/attn_nax_v2_multi.metal"),
    inputs: &[
        "q_pack",
        "r",
        "relp",
        "sink",
        "gate",
        "meta",
        "tree_meta",
        "ks0",
        "vs0",
        "ksc0",
        "vsc0",
        "ks1",
        "vs1",
        "ksc1",
        "vsc1",
        "ks2",
        "vs2",
        "ksc2",
        "vsc2",
        "ks3",
        "vs3",
        "ksc3",
        "vsc3",
        "ks4",
        "vs4",
        "ksc4",
        "vsc4",
    ],
    outputs: &["part"],
};

const DSIMD_PART_MULTI: K = K {
    name: "ik_attn_dsimd_part_multi",
    header: DSIMD_HDR,
    body: include_str!("../msl/attn_nax_v2_multi.metal"),
    inputs: &[
        "q", "r", "relp", "sink", "gate", "meta", "ks0", "vs0", "ks1", "vs1", "ks2", "vs2", "ks3",
        "vs3", "ks4", "vs4", "ks5", "vs5", "ks6", "vs6", "ks7", "vs7",
    ],
    outputs: &["part"],
};

const DSIMD_PART_MULTI_TREE: K = K {
    name: "ik_attn_dsimd_part_multi_tree",
    header: DSIMD_HDR_TREE,
    body: include_str!("../msl/attn_nax_v2_multi.metal"),
    inputs: &[
        "q",
        "r",
        "relp",
        "sink",
        "gate",
        "meta",
        "tree_meta",
        "ks0",
        "vs0",
        "ks1",
        "vs1",
        "ks2",
        "vs2",
        "ks3",
        "vs3",
        "ks4",
        "vs4",
        "ks5",
        "vs5",
        "ks6",
        "vs6",
        "ks7",
        "vs7",
    ],
    outputs: &["part"],
};

const COMBINE_MULTI: K = K {
    name: "ik_attn_combine_multi",
    header: COMMON,
    body: include_str!("../msl/attn_combine_multi.metal"),
    inputs: &["part", "sink", "gate", "cmeta"],
    outputs: &["out"],
};

const COMBINE_HFULL_MULTI_HDR: &str = concat!(
    "#define IK_COMBINE_HFULL_MULTI 1\n",
    include_str!("../msl/attn_common.metal"),
    "\n",
    include_str!("../msl/ik_hfull_common.metal")
);

const COMBINE_HFULL_MULTI: K = K {
    name: "ik_attn_combine_hfull_multi",
    header: COMBINE_HFULL_MULTI_HDR,
    body: include_str!("../msl/attn_combine_multi.metal"),
    inputs: &["part", "sink", "gate", "su_inv", "cmeta"],
    outputs: &["x_rot", "c_out"],
};

/// One slot's KV source and position metadata inside a multi-slot batched attention call.
pub struct MultiSlotIn<'a, B: Backend> {
    pub src: &'a KvSrc<B>,
    /// Starting row index of this slot in the stacked `q`, `r`, `sink`, `gate`, and output buffers.
    pub row_off: u32,
    /// Number of rows for this slot (`1..=MAX_DECODE_ROWS`).
    pub rows: u32,
    /// Starting sequence position (or tree root position) of this slot.
    pub pos0: u32,
    /// Optional branching verification tree (`None` for plain decode / linear chain).
    pub tree: Option<TreeRun<'a, B>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MultiStoreKind {
    Q8Coop,
    Float(Elem),
}

fn classify_slot<B: Backend>(
    kit: &Kit<B>,
    g: &Geometry,
    src: &KvSrc<B>,
    rows: u32,
) -> Option<MultiStoreKind> {
    if !kit.has_nax()
        || g.hd != 128
        || g.dr == 0
        || g.dr > 16
        || !(1..=MAX_DECODE_ROWS).contains(&rows)
    {
        return None;
    }
    let grp = g.group().ok()?;
    if grp > 16 {
        return None;
    }
    if !src.k.offset.is_multiple_of(16) || !src.v.offset.is_multiple_of(16) {
        return None;
    }
    if let Some(sc) = &src.scales {
        if g.window == 0 && sc.group == 128 && src.k.elem == Elem::U8 && src.v.elem == Elem::U8 {
            return Some(MultiStoreKind::Q8Coop);
        }
        return None;
    }
    if matches!(src.k.elem, Elem::BF16 | Elem::F16) && src.v.elem == src.k.elem {
        let rt_sg = decode_simd_rt_sg(rows);
        let n_rt = rows.div_ceil(rt_sg);
        if n_rt * grp <= 32 {
            return Some(MultiStoreKind::Float(src.k.elem));
        }
    }
    None
}

/// True when `src` + `g` + `rows` is eligible for multi-slot NAX v2 / packed-SIMD attention.
///
/// Strictly gated on `kit.has_nax()`, `HD == 128`, `DR <= 16`, `rows in 1..=16`, 16B KV offset
/// alignment, and either Q8 full (`window == 0, QG == 128`) or BF16/F16 sliding/full stores.
pub fn is_slot_eligible<B: Backend>(kit: &Kit<B>, g: &Geometry, src: &KvSrc<B>, rows: u32) -> bool {
    classify_slot(kit, g, src, rows).is_some()
}

/// Computes balanced chunk sizes (`<= max_per`) so `C = 6..8` Q8 splits `3+3, 4+3, 4+4` rather
/// than leaving a trailing 1-lane chunk.
fn balanced_chunk_ranges(n: usize, max_per: usize) -> Vec<(usize, usize)> {
    debug_assert!(n > 0 && max_per > 0);
    let n_chunks = n.div_ceil(max_per);
    let base = n / n_chunks;
    let rem = n % n_chunks;
    let mut out = Vec::with_capacity(n_chunks);
    let mut start = 0usize;
    for i in 0..n_chunks {
        let len = base + usize::from(i < rem);
        out.push((start, start + len));
        start += len;
    }
    out
}

#[derive(Clone, Copy)]
struct LanePlan {
    slot_idx: usize,
    chunk: u32,
    c0: u32,
    nch: u32,
    part_entry_off: u32,
    use_exp2_sink: bool,
}

#[derive(Clone, Copy)]
struct CombineRowDesc {
    global_row: u32,
    local_row: u32,
    use_exp2_sink: bool,
    nch: u32,
    part_entry_off: u32,
}

fn validate_multi_inputs<B: Backend>(
    g: &Geometry,
    inp: &AttnIn<'_, B>,
    slots: &[MultiSlotIn<'_, B>],
    out_for_check: Option<&View<B>>,
) -> Result<(u32, u32)> {
    let grp = g.group()?;
    let (hq, hkv, hd, dr) = (
        u64::from(g.hq),
        u64::from(g.hkv),
        u64::from(g.hd),
        u64::from(g.dr),
    );
    let mut max_row_end = 0u32;
    for (i, sl) in slots.iter().enumerate() {
        if !(1..=MAX_DECODE_ROWS).contains(&sl.rows) {
            return Err(shape(format!(
                "multi-slot attention slot {i}: rows={} (1..={MAX_DECODE_ROWS})",
                sl.rows
            )));
        }
        let end = sl
            .row_off
            .checked_add(sl.rows)
            .ok_or_else(|| shape("multi-slot attention row_off overflow".into()))?;
        max_row_end = max_row_end.max(end);
        // Pairwise disjoint row ranges.
        for (j, sl_j) in slots.iter().enumerate().skip(i + 1) {
            let end_j = sl_j
                .row_off
                .checked_add(sl_j.rows)
                .ok_or_else(|| shape("multi-slot attention row_off overflow".into()))?;
            if sl.row_off < end_j && sl_j.row_off < end {
                return Err(shape(format!(
                    "multi-slot attention overlapping row ranges: slot {i} [{}..{end}) vs slot {j} [{}..{end_j})",
                    sl.row_off, sl_j.row_off
                )));
            }
        }
        // Per-slot KV validation matching `attend::check`.
        let se = sl.src.k.elem;
        let len = u64::from(sl.src.cap) * hkv * hd;
        match &sl.src.scales {
            None if matches!(se, Elem::BF16 | Elem::F16 | Elem::F32) => {}
            Some(sc) if se == Elem::U8 => {
                if sc.group == 0 || !len.is_multiple_of(u64::from(sc.group)) {
                    return Err(shape(format!(
                        "8-bit source: group {} of {len} values",
                        sc.group
                    )));
                }
                exact("k scales", &sc.k, Elem::F32, len / u64::from(sc.group))?;
                exact("v scales", &sc.v, Elem::F32, len / u64::from(sc.group))?;
            }
            _ => {
                return Err(ops::OpsError::BadType {
                    what: "k",
                    elem: se,
                });
            }
        }
        exact("k", &sl.src.k, se, len)?;
        exact("v", &sl.src.v, se, len)?;
        let last = match &sl.tree {
            Some(tr) => u64::from(sl.pos0) + u64::from(tr.max_depth),
            None => u64::from(sl.pos0) + u64::from(sl.rows) - 1,
        };
        let first = g.lo(sl.pos0);
        let visible_keys =
            (last.saturating_sub(u64::from(first)) + 1).min(u64::from(u32::MAX)) as u32;
        let chunk = chunk_for_context(g.window, visible_keys, sl.src.scales.is_some());
        if last > u64::from(u32::MAX) - u64::from(chunk) {
            return Err(shape(format!(
                "attention of {} rows at {}",
                sl.rows, sl.pos0
            )));
        }
        if first < sl.src.origin || last - u64::from(first) + 1 > u64::from(sl.src.cap) {
            return Err(shape(format!(
                "attention at {}+{} reads keys {first}..={last}; the source holds {} rows from {}",
                sl.pos0, sl.rows, sl.src.cap, sl.src.origin
            )));
        }
    }

    let min_rows = u64::from(max_row_end);
    let check_stacked = |what: &'static str, v: &View<B>, min_elems: u64| -> Result<Elem> {
        if !v.elem.is_float() {
            return Err(ops::OpsError::BadType { what, elem: v.elem });
        }
        if v.len < min_elems {
            return Err(ops::OpsError::ViewMismatch {
                what,
                detail: format!("{} elements, need at least {min_elems}", v.len),
            });
        }
        Ok(v.elem)
    };
    check_stacked("q", inp.q, min_rows * hq * hd)?;
    check_stacked("r", inp.r, min_rows * hq * dr)?;
    float("relp", inp.relp, dr * u64::from(g.rel_len))?;
    check_stacked("sink", inp.sink, min_rows * hq)?;
    if let Some(gt) = inp.gate {
        check_stacked("gate", gt, min_rows * hq * hd)?;
    }
    if let Some(out) = out_for_check {
        let oe = check_stacked("out", out, min_rows * hq * hd)?;
        if !matches!(oe, Elem::BF16 | Elem::F32) {
            return Err(ops::OpsError::BadType {
                what: "out",
                elem: oe,
            });
        }
    }
    Ok((grp, max_row_end))
}

fn slice_attn_in<'a, B: Backend>(
    inp: &'a AttnIn<'a, B>,
    g: &Geometry,
    row_off: u32,
    rows: u32,
) -> (View<B>, View<B>, View<B>, Option<View<B>>) {
    let ro = u64::from(row_off);
    let ru = u64::from(rows);
    let q_stride = u64::from(g.hq) * u64::from(g.hd);
    let r_stride = u64::from(g.hq) * u64::from(g.dr);
    let s_stride = u64::from(g.hq);
    let q = inp.q.slice(ro * q_stride, ru * q_stride);
    let r = inp.r.slice(ro * r_stride, ru * r_stride);
    let sink = inp.sink.slice(ro * s_stride, ru * s_stride);
    let gate = inp.gate.map(|gt| gt.slice(ro * q_stride, ru * q_stride));
    (q, r, sink, gate)
}

fn run_single_slot_decode<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    inp: &AttnIn<'_, B>,
    sl: &MultiSlotIn<'_, B>,
    out: &View<B>,
) -> Result<()> {
    let q_stride = u64::from(g.hq) * u64::from(g.hd);
    let (q, r, sink, gate) = slice_attn_in(inp, g, sl.row_off, sl.rows);
    let sub_in = AttnIn {
        q: &q,
        r: &r,
        relp: inp.relp,
        sink: &sink,
        gate: gate.as_ref(),
    };
    let out_s = out.slice(
        u64::from(sl.row_off) * q_stride,
        u64::from(sl.rows) * q_stride,
    );
    match &sl.tree {
        Some(tr) => {
            attend::decode_tree(kit, batch, g, sl.src, &sub_in, sl.pos0, sl.rows, tr, &out_s)
        }
        None => attend::decode(kit, batch, g, sl.src, &sub_in, sl.pos0, sl.rows, &out_s),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_single_slot_decode_hfull<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    inp: &AttnIn<'_, B>,
    sl: &MultiSlotIn<'_, B>,
    su_inv: &View<B>,
    x_rot: &View<B>,
    c_out: &View<B>,
) -> Result<()> {
    let q_stride = u64::from(g.hq) * u64::from(g.hd);
    let (q, r, sink, gate) = slice_attn_in(inp, g, sl.row_off, sl.rows);
    let sub_in = AttnIn {
        q: &q,
        r: &r,
        relp: inp.relp,
        sink: &sink,
        gate: gate.as_ref(),
    };
    let x_rot_s = x_rot.slice(
        u64::from(sl.row_off) * q_stride,
        u64::from(sl.rows) * q_stride,
    );
    let c_out_s = c_out.slice(u64::from(sl.row_off), u64::from(sl.rows));
    attend::decode_with_hfull(
        kit,
        batch,
        g,
        sl.src,
        &sub_in,
        sl.pos0,
        sl.rows,
        sl.tree.as_ref(),
        su_inv,
        &x_rot_s,
        &c_out_s,
    )
}

fn pack_tree_meta<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    slots: &[MultiSlotIn<'_, B>],
    lane_indices: &[usize],
) -> Result<View<B>> {
    let b = kit.backend();
    let n_lanes = lane_indices.len();
    let total_words = n_lanes * TREE_META_STRIDE;
    let mut raw = vec![0u8; total_words * 4];
    for (l, &slot_idx) in lane_indices.iter().enumerate() {
        let Some(tr) = &slots[slot_idx].tree else {
            continue;
        };
        let base_b = l * TREE_META_STRIDE * 4;
        let read_sec =
            |view: &View<B>, word_off: usize, max_words: usize, dst: &mut [u8]| -> Result<()> {
                let nbytes = (view.bytes() as usize).min(max_words * 4);
                let off = base_b + word_off * 4;
                b.read(&view.buf, view.offset, &mut dst[off..off + nbytes])?;
                Ok(())
            };
        read_sec(tr.depths, 0, 16, &mut raw)?;
        read_sec(tr.leaf_masks, 16, 16, &mut raw)?;
        read_sec(tr.path_nodes, 32, 256, &mut raw)?;
        read_sec(tr.path_max_depth, 288, 16, &mut raw)?;
    }
    let view = kit.scratch(batch, Elem::U32, total_words as u64)?;
    b.write(&view.buf, view.offset, &raw)?;
    Ok(view)
}

fn upload_u32_scratch<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    words: &[u32],
) -> Result<View<B>> {
    let view = kit.scratch(batch, Elem::U32, words.len() as u64)?;
    kit.backend()
        .write(&view.buf, view.offset, &host::u32_bytes(words))?;
    Ok(view)
}

#[allow(clippy::too_many_arguments)]
fn launch_q8_coop_multi_chunk<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    grp: u32,
    inp: &AttnIn<'_, B>,
    slots: &[MultiSlotIn<'_, B>],
    plans: &[LanePlan],
    single: bool,
    out_or_part: &View<B>,
) -> Result<()> {
    let n_lanes = plans.len();
    debug_assert!((2..=Q8_SLOTS_PER_LAUNCH).contains(&n_lanes));

    let max_m_tot = plans
        .iter()
        .map(|p| slots[p.slot_idx].rows * grp)
        .max()
        .unwrap_or(1);
    let (tm, nsg) = nax2_q8_coop_tile(max_m_tot);
    let tg = nsg * 32;
    let q_split = inp.q.elem != Elem::F16;
    let q_planes: u32 = if q_split { 2 } else { 1 };
    let max_nch = plans.iter().map(|p| p.nch).max().unwrap_or(1);
    let any_tree = plans.iter().any(|p| slots[p.slot_idx].tree.is_some());

    let mut meta = vec![0u32; META_HEADER_WORDS + n_lanes * META_LANE_WORDS];
    meta[0] = g.hq;
    meta[1] = g.hkv;
    meta[2] = g.window;
    meta[3] = g.rel_len;
    meta[4] = g.scale.to_bits();
    meta[5] = n_lanes as u32;
    meta[6] = max_nch;
    meta[7] = 0;

    let mut q_pack_off_128 = 0u32;
    let mut max_m_pad = 0u32;
    let mut max_tiles = 0u32;
    let mut lane_slot_indices = Vec::with_capacity(n_lanes);

    for (l, p) in plans.iter().enumerate() {
        let sl = &slots[p.slot_idx];
        lane_slot_indices.push(p.slot_idx);
        let m_tot = sl.rows * grp;
        let m_pad = m_tot.div_ceil(tm) * tm;
        let lane_tiles = m_pad / tm;
        max_m_pad = max_m_pad.max(m_pad);
        max_tiles = max_tiles.max(lane_tiles);

        let base = META_HEADER_WORDS + l * META_LANE_WORDS;
        meta[base] = sl.pos0;
        meta[base + 1] = sl.rows;
        meta[base + 2] = sl.row_off;
        meta[base + 3] = q_pack_off_128;
        meta[base + 4] = m_pad;
        meta[base + 5] = sl.src.cap;
        meta[base + 6] = sl.src.origin;
        meta[base + 7] = p.c0;
        meta[base + 8] = p.nch;
        meta[base + 9] = 0; // key_start
        meta[base + 10] = p.part_entry_off;
        meta[base + 11] = p.chunk;
        if let Some(tr) = &sl.tree {
            meta[base + 12] = tr.max_depth;
            meta[base + 13] = tr.n_paths;
        }
        meta[base + 14] = lane_tiles;

        q_pack_off_128 = q_pack_off_128
            .checked_add(q_planes * g.hkv * m_pad)
            .ok_or_else(|| shape("q_pack_off_128 overflow".into()))?;
    }

    let meta_view = upload_u32_scratch(kit, batch, &meta)?;
    let tree_view = if any_tree {
        Some(pack_tree_meta(kit, batch, slots, &lane_slot_indices)?)
    } else {
        None
    };

    // 1. Pack Q for all lanes in ONE launch reusing `meta_view`.
    let q_pack = kit.scratch(batch, Elem::F16, u64::from(q_pack_off_128) * 128)?;
    let qpack_x = count(
        "nax2 q8 qpack multi",
        (u64::from(g.hkv) * u64::from(max_m_pad) * 32).div_ceil(256) * 256,
    )?;
    NAX2_Q8_QPACK_MULTI.run(
        kit,
        batch,
        &[
            ("QT", ty(inp.q.elem)),
            ("Q_SPLIT", TemplateValue::Bool(q_split)),
        ],
        &[Arg::Buf(inp.q), Arg::Buf(&meta_view)],
        &[&q_pack],
        [qpack_x, n_lanes as u32, 1],
        [256, 1, 1],
    )?;

    // 2. Launch cooperative native-int8 NAX v2 multi-slot chunk partial kernel.
    let tpl = [
        ("TM", int(tm)),
        ("NSG", int(nsg)),
        ("Q_SPLIT", TemplateValue::Bool(q_split)),
        ("DR", int(g.dr)),
        ("RT", ty(inp.r.elem)),
        ("SINGLE", TemplateValue::Bool(single)),
        ("HAS_G", TemplateValue::Bool(inp.gate.is_some())),
        ("OutT", ty(out_or_part.elem)),
    ];
    let mut args = Vec::with_capacity(7 + Q8_SLOTS_PER_LAUNCH * 4);
    args.extend([
        Arg::Buf(&q_pack),
        Arg::Buf(inp.r),
        Arg::Buf(inp.relp),
        Arg::Buf(inp.sink),
        Arg::Buf(inp.gate.unwrap_or(inp.q)),
        Arg::Buf(&meta_view),
    ]);
    if let Some(tv) = &tree_view {
        args.push(Arg::Buf(tv));
    }
    let first_src = slots[plans[0].slot_idx].src;
    let first_sc = first_src.scales.as_ref().expect("Q8 scales");
    for l in 0..Q8_SLOTS_PER_LAUNCH {
        let (src, sc) = if l < n_lanes {
            let s = slots[plans[l].slot_idx].src;
            (s, s.scales.as_ref().expect("Q8 scales"))
        } else {
            (first_src, first_sc)
        };
        args.extend([
            Arg::Buf(&src.k),
            Arg::Buf(&src.v),
            Arg::Buf(&sc.k),
            Arg::Buf(&sc.v),
        ]);
    }
    let kdef = if any_tree {
        &NAX2_PART_Q8_COOP_MULTI_TREE
    } else {
        &NAX2_PART_Q8_COOP_MULTI
    };
    kdef.run(
        kit,
        batch,
        &tpl,
        &args,
        &[out_or_part],
        [
            count(
                "attention nax2 q8 coop multi",
                u64::from(max_tiles) * u64::from(g.hkv) * u64::from(tg),
            )?,
            if single { 1 } else { max_nch },
            n_lanes as u32,
        ],
        [tg, 1, 1],
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_dsimd_float_multi_chunk<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    grp: u32,
    store_elem: Elem,
    inp: &AttnIn<'_, B>,
    slots: &[MultiSlotIn<'_, B>],
    plans: &[LanePlan],
    single: bool,
    out_or_part: &View<B>,
) -> Result<()> {
    let n_lanes = plans.len();
    debug_assert!((2..=FLOAT_SLOTS_PER_LAUNCH).contains(&n_lanes));

    let max_rows = plans
        .iter()
        .map(|p| slots[p.slot_idx].rows)
        .max()
        .unwrap_or(1);
    let rt_sg = decode_simd_rt_sg(max_rows);
    let n_rt = max_rows.div_ceil(rt_sg);
    let tg = n_rt * grp * 32;
    let max_nch = plans.iter().map(|p| p.nch).max().unwrap_or(1);
    let any_tree = plans.iter().any(|p| slots[p.slot_idx].tree.is_some());

    let mut meta = vec![0u32; META_HEADER_WORDS + n_lanes * META_LANE_WORDS];
    meta[0] = g.hq;
    meta[1] = g.hkv;
    meta[2] = g.window;
    meta[3] = g.rel_len;
    meta[4] = g.scale.to_bits();
    meta[5] = n_lanes as u32;
    meta[6] = max_nch;
    meta[7] = 0;

    let mut lane_slot_indices = Vec::with_capacity(n_lanes);
    for (l, p) in plans.iter().enumerate() {
        let sl = &slots[p.slot_idx];
        lane_slot_indices.push(p.slot_idx);
        let base = META_HEADER_WORDS + l * META_LANE_WORDS;
        meta[base] = sl.pos0;
        meta[base + 1] = sl.rows;
        meta[base + 2] = sl.row_off;
        meta[base + 5] = sl.src.cap;
        meta[base + 6] = sl.src.origin;
        meta[base + 7] = p.c0;
        meta[base + 8] = p.nch;
        meta[base + 9] = 0; // key_start
        meta[base + 10] = p.part_entry_off;
        meta[base + 11] = p.chunk;
        if let Some(tr) = &sl.tree {
            meta[base + 12] = tr.max_depth;
            meta[base + 13] = tr.n_paths;
        }
    }

    let meta_view = upload_u32_scratch(kit, batch, &meta)?;
    let tree_view = if any_tree {
        Some(pack_tree_meta(kit, batch, slots, &lane_slot_indices)?)
    } else {
        None
    };

    let tpl = [
        ("QT", ty(inp.q.elem)),
        ("DR", int(g.dr)),
        ("RT_SG", int(rt_sg)),
        ("SINGLE", TemplateValue::Bool(single)),
        ("HAS_G", TemplateValue::Bool(inp.gate.is_some())),
        ("OutT", ty(out_or_part.elem)),
        ("StoreT", ty(store_elem)),
    ];
    let mut args = Vec::with_capacity(7 + FLOAT_SLOTS_PER_LAUNCH * 2);
    args.extend([
        Arg::Buf(inp.q),
        Arg::Buf(inp.r),
        Arg::Buf(inp.relp),
        Arg::Buf(inp.sink),
        Arg::Buf(inp.gate.unwrap_or(inp.q)),
        Arg::Buf(&meta_view),
    ]);
    if let Some(tv) = &tree_view {
        args.push(Arg::Buf(tv));
    }
    let first_src = slots[plans[0].slot_idx].src;
    for l in 0..FLOAT_SLOTS_PER_LAUNCH {
        let src = if l < n_lanes {
            slots[plans[l].slot_idx].src
        } else {
            first_src
        };
        args.extend([Arg::Buf(&src.k), Arg::Buf(&src.v)]);
    }
    let kdef = if any_tree {
        &DSIMD_PART_MULTI_TREE
    } else {
        &DSIMD_PART_MULTI
    };
    kdef.run(
        kit,
        batch,
        &tpl,
        &args,
        &[out_or_part],
        [
            count("attention dsimd multi", u64::from(g.hkv) * u64::from(tg))?,
            if single { 1 } else { max_nch },
            n_lanes as u32,
        ],
        [tg, 1, 1],
    )
}

fn build_cmeta<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    hq: u32,
    rows: &[CombineRowDesc],
) -> Result<View<B>> {
    let mut words = Vec::with_capacity(4 + rows.len() * 4);
    words.extend_from_slice(&[hq, rows.len() as u32, 0, 0]);
    for r in rows {
        let word1 = (r.local_row & 0xffff) | (u32::from(r.use_exp2_sink) << 16);
        words.extend_from_slice(&[r.global_row, word1, r.nch, r.part_entry_off]);
    }
    upload_u32_scratch(kit, batch, &words)
}

#[allow(clippy::too_many_arguments)]
fn run_combine_multi<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    part: &View<B>,
    inp: &AttnIn<'_, B>,
    rows: &[CombineRowDesc],
    out: &View<B>,
) -> Result<()> {
    let any_deep = rows.iter().any(|r| r.nch >= 64);
    let nsg = if any_deep { 8u32 } else { 1u32 };
    let tg = nsg * 32;
    let cmeta = build_cmeta(kit, batch, g.hq, rows)?;
    COMBINE_MULTI.run(
        kit,
        batch,
        &[
            ("NSG", int(nsg)),
            ("OutT", ty(out.elem)),
            ("HAS_G", TemplateValue::Bool(inp.gate.is_some())),
        ],
        &[
            Arg::Buf(part),
            Arg::Buf(inp.sink),
            Arg::Buf(inp.gate.unwrap_or(inp.q)),
            Arg::Buf(&cmeta),
        ],
        &[out],
        [
            count(
                "attention combine multi",
                rows.len() as u64 * u64::from(g.hq) * u64::from(tg),
            )?,
            1,
            1,
        ],
        [tg, 1, 1],
    )
}

#[allow(clippy::too_many_arguments)]
fn run_combine_hfull_multi<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    part: &View<B>,
    inp: &AttnIn<'_, B>,
    rows: &[CombineRowDesc],
    su_inv: &View<B>,
    x_rot: &View<B>,
    c_out: &View<B>,
) -> Result<()> {
    let k_dim = g.hq * g.hd;
    let num_sgs = k_dim / 128;
    let tg = num_sgs * 32;
    let cmeta = build_cmeta(kit, batch, g.hq, rows)?;
    COMBINE_HFULL_MULTI.run(
        kit,
        batch,
        &[
            ("HD", int(g.hd)),
            ("HQ", int(g.hq)),
            ("K_DIM", int(k_dim)),
            ("NUM_SGS", int(num_sgs)),
            ("HAS_G", TemplateValue::Bool(inp.gate.is_some())),
        ],
        &[
            Arg::Buf(part),
            Arg::Buf(inp.sink),
            Arg::Buf(inp.gate.unwrap_or(inp.q)),
            Arg::Buf(su_inv),
            Arg::Buf(&cmeta),
        ],
        &[x_rot, c_out],
        [
            count(
                "attention combine hfull multi",
                rows.len() as u64 * u64::from(tg),
            )?,
            1,
            1,
        ],
        [tg, 1, 1],
    )
}

struct PlannedMultiLaunch {
    kind: MultiStoreKind,
    single: bool,
    plans: Vec<LanePlan>,
}

struct MultiLaunchPlan {
    fallbacks: Vec<usize>,
    launches: Vec<PlannedMultiLaunch>,
    combine_rows: Vec<CombineRowDesc>,
    total_part_entries: u64,
}

/// Partition `slots` into homogeneous `(store_kind, occupancy_tier)` buckets, split oversized
/// buckets into balanced multi-slot chunks, and isolate any ineligible or singleton slots for
/// clean single-slot delegation.
fn plan_multi_launches<B: Backend>(
    kit: &Kit<B>,
    g: &Geometry,
    grp: u32,
    slots: &[MultiSlotIn<'_, B>],
    always_part: bool,
) -> Result<MultiLaunchPlan> {
    // 6 occupancy buckets: (Q8Coop | BF16 | F16) x (narrow | wide).
    let mut buckets: [(MultiStoreKind, Vec<usize>); 6] = [
        (MultiStoreKind::Q8Coop, Vec::new()),
        (MultiStoreKind::Q8Coop, Vec::new()),
        (MultiStoreKind::Float(Elem::BF16), Vec::new()),
        (MultiStoreKind::Float(Elem::BF16), Vec::new()),
        (MultiStoreKind::Float(Elem::F16), Vec::new()),
        (MultiStoreKind::Float(Elem::F16), Vec::new()),
    ];
    let mut single_fallbacks = Vec::new();

    for (idx, sl) in slots.iter().enumerate() {
        match classify_slot(kit, g, sl.src, sl.rows) {
            Some(MultiStoreKind::Q8Coop) => {
                // Narrow: rows * G <= 24 -> TM <= 24 (<= 14.5 KiB SMEM, 2 TGs/core on M5 Max).
                // Wide:   rows * G >  24 -> TM = 48|64 (> 16 KiB SMEM, 1 TG/core).
                let bi = if sl.rows * grp <= 24 { 0 } else { 1 };
                buckets[bi].1.push(idx);
            }
            Some(MultiStoreKind::Float(Elem::BF16)) => {
                // Narrow: rows <= 8 (tg <= 192); wide: rows 9..=16 (tg = 288..384).
                let bi = if sl.rows <= 8 { 2 } else { 3 };
                buckets[bi].1.push(idx);
            }
            Some(MultiStoreKind::Float(Elem::F16)) => {
                let bi = if sl.rows <= 8 { 4 } else { 5 };
                buckets[bi].1.push(idx);
            }
            Some(MultiStoreKind::Float(_)) | None => {
                single_fallbacks.push(idx);
            }
        }
    }

    let mut launches = Vec::new();
    let mut combine_rows = Vec::new();
    let mut total_part_entries = 0u64;

    for (kind, idxs) in buckets {
        if idxs.is_empty() {
            continue;
        }
        if idxs.len() == 1 {
            single_fallbacks.push(idxs[0]);
            continue;
        }
        let max_per = match kind {
            MultiStoreKind::Q8Coop => Q8_SLOTS_PER_LAUNCH,
            MultiStoreKind::Float(_) => FLOAT_SLOTS_PER_LAUNCH,
        };
        let is_q8 = matches!(kind, MultiStoreKind::Q8Coop);
        for (start, end) in balanced_chunk_ranges(idxs.len(), max_per) {
            let chunk_idxs = &idxs[start..end];
            let mut plans = Vec::with_capacity(chunk_idxs.len());
            let mut all_nch1 = true;
            for &slot_idx in chunk_idxs {
                let sl = &slots[slot_idx];
                let (last, visible_keys) =
                    decode_visible_keys(g, sl.pos0, sl.rows, sl.tree.as_ref().map(|t| t.max_depth));
                let chunk = chunk_for_context(g.window, visible_keys, is_q8);
                let c0 = g.lo(sl.pos0) / chunk;
                let nch = last / chunk - c0 + 1;
                if nch > 1 {
                    all_nch1 = false;
                }
                plans.push(LanePlan {
                    slot_idx,
                    chunk,
                    c0,
                    nch,
                    part_entry_off: 0,
                    use_exp2_sink: is_q8 && !always_part && nch == 1,
                });
            }
            let single = !always_part && all_nch1;
            if !single {
                for p in &mut plans {
                    let sl = &slots[p.slot_idx];
                    let off_u32 = u32::try_from(total_part_entries).map_err(|_| {
                        shape("multi-slot partial buffer entry offset overflow".into())
                    })?;
                    p.part_entry_off = off_u32;
                    let lane_entries = u64::from(sl.rows) * u64::from(g.hq) * u64::from(p.nch);
                    total_part_entries = total_part_entries
                        .checked_add(lane_entries)
                        .ok_or_else(|| shape("multi-slot partial buffer size overflow".into()))?;
                    for local_row in 0..sl.rows {
                        combine_rows.push(CombineRowDesc {
                            global_row: sl.row_off + local_row,
                            local_row,
                            use_exp2_sink: p.use_exp2_sink,
                            nch: p.nch,
                            part_entry_off: off_u32,
                        });
                    }
                }
            }
            launches.push(PlannedMultiLaunch {
                kind,
                single,
                plans,
            });
        }
    }

    Ok(MultiLaunchPlan {
        fallbacks: single_fallbacks,
        launches,
        combine_rows,
        total_part_entries,
    })
}

/// Multi-slot decode/tree attention writing into stacked `out [span_rows, hq, 128]` (`F32` or
/// `BF16`). Strictly 0-ULP byte-identical to looping [`attend::decode`] / [`attend::decode_tree`]
/// per slot.
#[allow(clippy::too_many_arguments)]
pub fn decode_multi<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    inp: &AttnIn<'_, B>,
    slots: &[MultiSlotIn<'_, B>],
    out: &View<B>,
) -> Result<()> {
    if slots.is_empty() {
        return Ok(());
    }
    let (grp, _) = validate_multi_inputs(g, inp, slots, Some(out))?;
    if slots.len() == 1 || !kit.has_nax() {
        for sl in slots {
            run_single_slot_decode(kit, batch, g, inp, sl, out)?;
        }
        return Ok(());
    }

    let MultiLaunchPlan {
        fallbacks,
        launches,
        combine_rows,
        total_part_entries,
    } = plan_multi_launches(kit, g, grp, slots, false)?;

    let part_opt = (total_part_entries > 0)
        .then(|| kit.scratch(batch, Elem::F32, total_part_entries * (u64::from(g.hd) + 2)))
        .transpose()?;

    for launch in &launches {
        let dst = if launch.single {
            out
        } else {
            part_opt.as_ref().expect("part scratch allocated")
        };
        match launch.kind {
            MultiStoreKind::Q8Coop => {
                launch_q8_coop_multi_chunk(
                    kit,
                    batch,
                    g,
                    grp,
                    inp,
                    slots,
                    &launch.plans,
                    launch.single,
                    dst,
                )?;
            }
            MultiStoreKind::Float(store_elem) => {
                launch_dsimd_float_multi_chunk(
                    kit,
                    batch,
                    g,
                    grp,
                    store_elem,
                    inp,
                    slots,
                    &launch.plans,
                    launch.single,
                    dst,
                )?;
            }
        }
    }

    if let Some(part) = &part_opt {
        run_combine_multi(kit, batch, g, part, inp, &combine_rows, out)?;
    }

    for idx in fallbacks {
        run_single_slot_decode(kit, batch, g, inp, &slots[idx], out)?;
    }
    Ok(())
}

/// Multi-slot decode/tree attention with fused `ik_attn_combine_hfull_multi`, writing rotated
/// `(x_rot [span_rows, hq*hd] F16, c_out [span_rows] F32)` directly. Strictly 0-ULP byte-identical
/// to looping [`attend::decode_with_hfull`] per slot.
#[allow(clippy::too_many_arguments)]
pub fn decode_with_hfull_multi<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    inp: &AttnIn<'_, B>,
    slots: &[MultiSlotIn<'_, B>],
    su_inv: &View<B>,
    x_rot: &View<B>,
    c_out: &View<B>,
) -> Result<()> {
    if slots.is_empty() {
        return Ok(());
    }
    let (grp, max_row_end) = validate_multi_inputs(g, inp, slots, None)?;
    let k_dim = g.hq * g.hd;
    exact("su_inv", su_inv, Elem::F16, u64::from(k_dim))?;
    if x_rot.elem != Elem::F16 || x_rot.len < u64::from(max_row_end) * u64::from(k_dim) {
        return Err(ops::OpsError::ViewMismatch {
            what: "x_rot",
            detail: format!(
                "{} {:?} elements, need at least {} F16",
                x_rot.len,
                x_rot.elem,
                u64::from(max_row_end) * u64::from(k_dim)
            ),
        });
    }
    if c_out.elem != Elem::F32 || c_out.len < u64::from(max_row_end) {
        return Err(ops::OpsError::ViewMismatch {
            what: "c_out",
            detail: format!(
                "{} {:?} elements, need at least {} F32",
                c_out.len, c_out.elem, max_row_end
            ),
        });
    }
    for (i, sl) in slots.iter().enumerate() {
        if !can_combine_hfull_for_store(
            g,
            sl.pos0,
            sl.rows,
            sl.tree.as_ref().map(|t| t.max_depth),
            sl.src.scales.is_some(),
        ) {
            return Err(shape(format!(
                "decode_with_hfull_multi slot {i} unsupported geometry/nch: {g:?} pos0={} rows={}",
                sl.pos0, sl.rows
            )));
        }
    }

    if slots.len() == 1 || !kit.has_nax() {
        for sl in slots {
            run_single_slot_decode_hfull(kit, batch, g, inp, sl, su_inv, x_rot, c_out)?;
        }
        return Ok(());
    }

    let MultiLaunchPlan {
        fallbacks,
        launches,
        combine_rows,
        total_part_entries,
    } = plan_multi_launches(kit, g, grp, slots, true)?;

    if !launches.is_empty() {
        let part = kit.scratch(batch, Elem::F32, total_part_entries * (u64::from(g.hd) + 2))?;
        for launch in &launches {
            match launch.kind {
                MultiStoreKind::Q8Coop => {
                    launch_q8_coop_multi_chunk(
                        kit,
                        batch,
                        g,
                        grp,
                        inp,
                        slots,
                        &launch.plans,
                        false,
                        &part,
                    )?;
                }
                MultiStoreKind::Float(store_elem) => {
                    launch_dsimd_float_multi_chunk(
                        kit,
                        batch,
                        g,
                        grp,
                        store_elem,
                        inp,
                        slots,
                        &launch.plans,
                        false,
                        &part,
                    )?;
                }
            }
        }
        run_combine_hfull_multi(
            kit,
            batch,
            g,
            &part,
            inp,
            &combine_rows,
            su_inv,
            x_rot,
            c_out,
        )?;
    }

    for idx in fallbacks {
        run_single_slot_decode_hfull(kit, batch, g, inp, &slots[idx], su_inv, x_rot, c_out)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn balanced_chunks_cover_every_lane_without_singletons() {
        for max_per in [Q8_SLOTS_PER_LAUNCH, FLOAT_SLOTS_PER_LAUNCH] {
            for n in 2..=24 {
                let ranges = balanced_chunk_ranges(n, max_per);
                assert_eq!(ranges.first().unwrap().0, 0);
                assert_eq!(ranges.last().unwrap().1, n);
                let mut prev = 0usize;
                let mut min_len = usize::MAX;
                let mut max_len = 0usize;
                for (s, e) in ranges {
                    assert_eq!(s, prev);
                    let len = e - s;
                    assert!(
                        (2..=max_per).contains(&len),
                        "n={n} max_per={max_per} len={len}"
                    );
                    min_len = min_len.min(len);
                    max_len = max_len.max(len);
                    prev = e;
                }
                assert!(max_len - min_len <= 1, "unbalanced chunks for n={n}");
            }
        }
        assert_eq!(balanced_chunk_ranges(6, 5), vec![(0, 3), (3, 6)]);
        assert_eq!(balanced_chunk_ranges(7, 5), vec![(0, 4), (4, 7)]);
        assert_eq!(balanced_chunk_ranges(8, 5), vec![(0, 4), (4, 8)]);
        assert_eq!(balanced_chunk_ranges(8, 8), vec![(0, 8)]);
        assert_eq!(balanced_chunk_ranges(12, 8), vec![(0, 6), (6, 12)]);
        assert_eq!(balanced_chunk_ranges(12, 5), vec![(0, 4), (4, 8), (8, 12)]);
    }

    #[test]
    fn metal_buffer_budgets_strictly_within_31() {
        // Every multi-slot kernel must bind <= 31 total buffers (inputs + outputs).
        for k in [
            &NAX2_Q8_QPACK_MULTI,
            &NAX2_PART_Q8_COOP_MULTI,
            &NAX2_PART_Q8_COOP_MULTI_TREE,
            &DSIMD_PART_MULTI,
            &DSIMD_PART_MULTI_TREE,
            &COMBINE_MULTI,
            &COMBINE_HFULL_MULTI,
        ] {
            let total = k.inputs.len() + k.outputs.len();
            assert!(
                total <= 31,
                "kernel `{}` binds {total} buffers (> 31 Metal limit)",
                k.name
            );
        }
    }
}
