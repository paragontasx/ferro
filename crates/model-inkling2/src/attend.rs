//! The relative attention of §5.4 on the GPU, in two forms:
//! [`decode`] for 1–8 rows (decode and the drafter's verify) and [`prefill`] for up to 4,096 rows.
//!
//! Both read K and V **from the store** (the caller has written the rows' own K/V there first, EI-D9) and never
//! materialise a score matrix. The arithmetic is fixed by key position alone (`msl/attn_common.metal`): keys in
//! ascending position, in chunks of [`ATTN_CHUNK`] aligned to absolute positions; inside a chunk a running softmax
//! updated key by key; chunks folded in order; the sink logit last. So a row's bytes do not depend on the other rows,
//! the row count, the form (decode or prefill), the query-row tile or the key tile: tested in `tests/attend.rs`.
//!
//! Inputs per row (the caller's §5.4 up to the store): `q` `[hq][hd]` after the scaled clip (and × τ on full
//! visits), `r` `[hq][dr]` likewise, `sink` `[hq]`, optionally `gate` `[hq·hd]` (then out = o · sigmoid(gate), the
//! input of `o_proj`). Query head `h` reads key head `h / (hq / hkv)`. The score of key `j` for the row at position
//! `p` is `q·k_j · scale + bias[p − j]`, `bias[d] = Σ_i r[i] · relp[i][d]` for `d < rel_len`, 0 beyond; keys with
//! `p − j ≥ window` are not visible on sliding visits.

use gpu_rt::{Arg, Backend, Elem, TemplateValue, View};

use crate::gpu::{K, Kit, Result, count, exact, float, int, shape, ty};

const COMMON: &str = include_str!("../msl/attn_common.metal");
/// The common header with the 8-bit store's key loop compiled in (T17b, §6.1).
const COMMON_Q8: &str = concat!(
    "#define IK_Q8 1\n",
    include_str!("../msl/attn_common.metal")
);
const COMMON_TREE: &str = concat!(
    "#define IK_TREE 1\n",
    include_str!("../msl/attn_common.metal")
);
const COMMON_Q8_TREE: &str = concat!(
    "#define IK_Q8 1\n#define IK_TREE 1\n",
    include_str!("../msl/attn_common.metal")
);

const PART: K = K {
    name: "ik_attn_part",
    header: COMMON,
    body: include_str!("../msl/attn_part.metal"),
    inputs: &[
        "q", "r", "relp", "ks", "vs", "sink", "gate", "pos0", "rows", "hq", "hkv", "cap", "origin",
        "window", "rel_len", "scale", "c0", "nch", "rt",
    ],
    outputs: &["part"],
};
/// [`PART`] over the 8-bit store: K/V codes and their scales.
const PART_Q8: K = K {
    name: "ik_attn_part_q8",
    header: COMMON_Q8,
    body: include_str!("../msl/attn_part.metal"),
    inputs: &[
        "q", "r", "relp", "ks", "vs", "ksc", "vsc", "sink", "gate", "pos0", "rows", "hq", "hkv",
        "cap", "origin", "window", "rel_len", "scale", "c0", "nch", "rt",
    ],
    outputs: &["part"],
};
const PART_TREE: K = K {
    name: "ik_attn_part_tree",
    header: COMMON_TREE,
    body: include_str!("../msl/attn_part.metal"),
    inputs: &[
        "q",
        "r",
        "relp",
        "ks",
        "vs",
        "sink",
        "gate",
        "depths",
        "leaf_masks",
        "path_nodes",
        "path_max_depth",
        "pos0",
        "rows",
        "hq",
        "hkv",
        "cap",
        "origin",
        "window",
        "rel_len",
        "scale",
        "c0",
        "nch",
        "rt",
        "max_depth",
        "n_paths",
    ],
    outputs: &["part"],
};
const PART_Q8_TREE: K = K {
    name: "ik_attn_part_q8_tree",
    header: COMMON_Q8_TREE,
    body: include_str!("../msl/attn_part.metal"),
    inputs: &[
        "q",
        "r",
        "relp",
        "ks",
        "vs",
        "ksc",
        "vsc",
        "sink",
        "gate",
        "depths",
        "leaf_masks",
        "path_nodes",
        "path_max_depth",
        "pos0",
        "rows",
        "hq",
        "hkv",
        "cap",
        "origin",
        "window",
        "rel_len",
        "scale",
        "c0",
        "nch",
        "rt",
        "max_depth",
        "n_paths",
    ],
    outputs: &["part"],
};
const COMBINE: K = K {
    name: "ik_attn_combine",
    header: COMMON,
    body: include_str!("../msl/attn_combine.metal"),
    inputs: &["part", "sink", "gate", "nch"],
    outputs: &["out"],
};
const COMBINE_HFULL_HDR: &str = concat!(
    include_str!("../msl/attn_common.metal"),
    "\n",
    include_str!("../msl/ik_hfull_common.metal")
);
const COMBINE_HFULL: K = K {
    name: "ik_attn_combine_hfull",
    header: COMBINE_HFULL_HDR,
    body: include_str!("../msl/attn_combine_hfull.metal"),
    inputs: &["part", "sink", "gate", "su_inv", "nch"],
    outputs: &["x_rot", "c_out"],
};
const PREFILL: K = K {
    name: "ik_attn_prefill",
    header: COMMON,
    body: include_str!("../msl/attn_prefill.metal"),
    inputs: &[
        "q", "r", "relp", "ks", "vs", "sink", "gate", "pos0", "rows", "hq", "hkv", "cap", "origin",
        "window", "rel_len", "scale", "rt",
    ],
    outputs: &["out"],
};

/// [`PREFILL`] over the 8-bit store.
const PREFILL_Q8: K = K {
    name: "ik_attn_prefill_q8",
    header: COMMON_Q8,
    body: include_str!("../msl/attn_prefill.metal"),
    inputs: &[
        "q", "r", "relp", "ks", "vs", "ksc", "vsc", "sink", "gate", "pos0", "rows", "hq", "hkv",
        "cap", "origin", "window", "rel_len", "scale", "rt",
    ],
    outputs: &["out"],
};
const NAX2_PACK_HDR: &str = "#pragma clang fp contract(off)\n";
const NAX2_PACK_HDR_Q8: &str = "#define IK_Q8 1\n#pragma clang fp contract(off)\n";
const NAX2_HDR: &str = "\
#pragma clang fp contract(off)\n\
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n\
using namespace mpp::tensor_ops;\n\
inline uint ik_nax2_lo(uint p, uint window) {\n\
  return (window > 0u && p + 1u > window) ? p + 1u - window : 0u;\n\
}\n";
const NAX2_HDR_Q8: &str = "\
#define IK_Q8 1\n\
#pragma clang fp contract(off)\n\
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n\
using namespace mpp::tensor_ops;\n\
inline uint ik_nax2_lo(uint p, uint window) {\n\
  return (window > 0u && p + 1u > window) ? p + 1u - window : 0u;\n\
}\n";
const NAX2_HDR_TREE: &str = "\
#define IK_TREE 1\n\
#pragma clang fp contract(off)\n\
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n\
using namespace mpp::tensor_ops;\n\
inline uint ik_nax2_lo(uint p, uint window) {\n\
  return (window > 0u && p + 1u > window) ? p + 1u - window : 0u;\n\
}\n";
const NAX2_HDR_Q8_TREE: &str = "\
#define IK_Q8 1\n\
#define IK_TREE 1\n\
#pragma clang fp contract(off)\n\
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n\
using namespace mpp::tensor_ops;\n\
inline uint ik_nax2_lo(uint p, uint window) {\n\
  return (window > 0u && p + 1u > window) ? p + 1u - window : 0u;\n\
}\n";

const NAX2_QPACK: K = K {
    name: "ik_attn_nax2_qpack",
    header: NAX2_PACK_HDR,
    body: include_str!("../msl/attn_nax_v2_qpack.metal"),
    inputs: &[
        "q", "relp", "rows", "rows_pad", "hq", "dr", "rel_len", "scale",
    ],
    outputs: &["q_pack", "relp_t"],
};
const NAX2_KVPACK: K = K {
    name: "ik_attn_nax2_kvpack",
    header: NAX2_PACK_HDR,
    body: include_str!("../msl/attn_nax_v2_kvpack.metal"),
    inputs: &[
        "ks", "vs", "k0", "ta", "tb", "n_pad", "hkv", "cap", "origin",
    ],
    outputs: &["k_pack", "v_pack"],
};
const NAX2_KVPACK_Q8: K = K {
    name: "ik_attn_nax2_kvpack_q8",
    header: NAX2_PACK_HDR_Q8,
    body: include_str!("../msl/attn_nax_v2_kvpack.metal"),
    inputs: &[
        "ks", "vs", "ksc", "vsc", "k0", "ta", "tb", "n_pad", "hkv", "cap", "origin",
    ],
    outputs: &["k_pack", "v_pack"],
};
const NAX2_PREFILL: K = K {
    name: "ik_attn_nax2_prefill",
    header: NAX2_HDR,
    body: include_str!("../msl/attn_nax_v2_prefill.metal"),
    inputs: &[
        "q_pack", "k_pack", "v_pack", "r", "relp_t", "sink", "gate", "pos0", "rows", "rows_pad",
        "hq", "hkv", "window", "rel_len", "k0", "n_pad", "slab_ta", "slab_tb",
    ],
    outputs: &["out", "m_buf", "l_buf"],
};
const NAX2_PART: K = K {
    name: "ik_attn_nax2_part",
    header: NAX2_HDR,
    body: include_str!("../msl/attn_nax_v2_part.metal"),
    inputs: &[
        "q", "r", "relp", "ks", "vs", "sink", "gate", "pos0", "rows", "hq", "hkv", "cap", "origin",
        "window", "rel_len", "scale", "c0", "nch",
    ],
    outputs: &["part"],
};
const NAX2_PART_Q8: K = K {
    name: "ik_attn_nax2_part_q8",
    header: NAX2_HDR_Q8,
    body: include_str!("../msl/attn_nax_v2_part.metal"),
    inputs: &[
        "q", "r", "relp", "ks", "vs", "ksc", "vsc", "sink", "gate", "pos0", "rows", "hq", "hkv",
        "cap", "origin", "window", "rel_len", "scale", "c0", "nch",
    ],
    outputs: &["part"],
};
const NAX2_PART_TREE: K = K {
    name: "ik_attn_nax2_part_tree",
    header: NAX2_HDR_TREE,
    body: include_str!("../msl/attn_nax_v2_part.metal"),
    inputs: &[
        "q",
        "r",
        "relp",
        "ks",
        "vs",
        "sink",
        "gate",
        "depths",
        "leaf_masks",
        "path_nodes",
        "path_max_depth",
        "pos0",
        "rows",
        "hq",
        "hkv",
        "cap",
        "origin",
        "window",
        "rel_len",
        "scale",
        "c0",
        "nch",
        "max_depth",
        "n_paths",
    ],
    outputs: &["part"],
};
const NAX2_PART_Q8_TREE: K = K {
    name: "ik_attn_nax2_part_q8_tree",
    header: NAX2_HDR_Q8_TREE,
    body: include_str!("../msl/attn_nax_v2_part.metal"),
    inputs: &[
        "q",
        "r",
        "relp",
        "ks",
        "vs",
        "ksc",
        "vsc",
        "sink",
        "gate",
        "depths",
        "leaf_masks",
        "path_nodes",
        "path_max_depth",
        "pos0",
        "rows",
        "hq",
        "hkv",
        "cap",
        "origin",
        "window",
        "rel_len",
        "scale",
        "c0",
        "nch",
        "max_depth",
        "n_paths",
    ],
    outputs: &["part"],
};

const DSIMD_HDR: &str = include_str!("../msl/attn_decode_simd_hdr.metal");
const DSIMD_HDR_Q8: &str = concat!(
    "#define IK_Q8 1\n",
    include_str!("../msl/attn_decode_simd_hdr.metal")
);
const DSIMD_HDR_TREE: &str = concat!(
    "#define IK_TREE 1\n",
    include_str!("../msl/attn_decode_simd_hdr.metal")
);
const DSIMD_HDR_Q8_TREE: &str = concat!(
    "#define IK_Q8 1\n#define IK_TREE 1\n",
    include_str!("../msl/attn_decode_simd_hdr.metal")
);

const DSIMD_PART: K = K {
    name: "ik_attn_dsimd_part",
    header: DSIMD_HDR,
    body: include_str!("../msl/attn_decode_simd.metal"),
    inputs: &[
        "q", "r", "relp", "ks", "vs", "sink", "gate", "pos0", "rows", "hq", "hkv", "cap", "origin",
        "window", "rel_len", "scale", "c0", "nch",
    ],
    outputs: &["part"],
};
const DSIMD_PART_Q8: K = K {
    name: "ik_attn_dsimd_part_q8",
    header: DSIMD_HDR_Q8,
    body: include_str!("../msl/attn_decode_simd.metal"),
    inputs: &[
        "q", "r", "relp", "ks", "vs", "ksc", "vsc", "sink", "gate", "pos0", "rows", "hq", "hkv",
        "cap", "origin", "window", "rel_len", "scale", "c0", "nch",
    ],
    outputs: &["part"],
};
const DSIMD_PART_TREE: K = K {
    name: "ik_attn_dsimd_part_tree",
    header: DSIMD_HDR_TREE,
    body: include_str!("../msl/attn_decode_simd.metal"),
    inputs: &[
        "q",
        "r",
        "relp",
        "ks",
        "vs",
        "sink",
        "gate",
        "depths",
        "leaf_masks",
        "path_nodes",
        "path_max_depth",
        "pos0",
        "rows",
        "hq",
        "hkv",
        "cap",
        "origin",
        "window",
        "rel_len",
        "scale",
        "c0",
        "nch",
        "max_depth",
        "n_paths",
    ],
    outputs: &["part"],
};
const DSIMD_PART_Q8_TREE: K = K {
    name: "ik_attn_dsimd_part_q8_tree",
    header: DSIMD_HDR_Q8_TREE,
    body: include_str!("../msl/attn_decode_simd.metal"),
    inputs: &[
        "q",
        "r",
        "relp",
        "ks",
        "vs",
        "ksc",
        "vsc",
        "sink",
        "gate",
        "depths",
        "leaf_masks",
        "path_nodes",
        "path_max_depth",
        "pos0",
        "rows",
        "hq",
        "hkv",
        "cap",
        "origin",
        "window",
        "rel_len",
        "scale",
        "c0",
        "nch",
        "max_depth",
        "n_paths",
    ],
    outputs: &["part"],
};

const fn decode_simd_rt_sg(rows: u32) -> u32 {
    if rows <= 1 {
        1
    } else if rows <= 2 {
        2
    } else {
        4
    }
}

fn can_use_decode_simd<B: Backend>(g: &Geometry, src: &KvSrc<B>, rows: u32) -> bool {
    let Ok(grp) = g.group() else {
        return false;
    };
    let q8_ok = src
        .scales
        .as_ref()
        .is_none_or(|sc| sc.group >= 4 && sc.group.is_multiple_of(4));
    let rt_sg = decode_simd_rt_sg(rows);
    let n_rt = rows.div_ceil(rt_sg);
    g.hd == 128 && g.dr <= 16 && q8_ok && n_rt * grp <= 32
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DecodeAttnPath {
    Nax2,
    DecodeSimd,
    Fallback,
}

fn choose_decode_attn_path<B: Backend>(
    kit: &Kit<B>,
    g: &Geometry,
    src: &KvSrc<B>,
    rows: u32,
) -> Result<DecodeAttnPath> {
    if can_use_decode_simd(g, src, rows) {
        return Ok(DecodeAttnPath::DecodeSimd);
    }
    let grp = g.group()?;
    if kit.has_nax() && g.hd == 128 && g.dr <= 16 && grp <= 16 {
        return Ok(DecodeAttnPath::Nax2);
    }
    Ok(DecodeAttnPath::Fallback)
}

/// Launches single-pass packed-butterfly register-tiled FP32 SIMD decode/tree attention
/// (`DSIMD_PART*`), reading each KV tile once across all `1..=16` rows and query heads sharing
/// `kvh`.
#[allow(clippy::too_many_arguments)]
fn run_decode_simd<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    src: &KvSrc<B>,
    inp: &AttnIn<'_, B>,
    pos0: u32,
    rows: u32,
    tree: Option<&crate::tree::TreeRun<'_, B>>,
    c0: u32,
    nch: u32,
    single: bool,
    out: &View<B>,
) -> Result<()> {
    let grp = g.group()?;
    let chunk = chunk_for(g.window);
    let se = src.k.elem;
    let is_q8 = src.scales.is_some();
    let rt_sg = decode_simd_rt_sg(rows);
    let n_rt = rows.div_ceil(rt_sg);
    let tg = n_rt * grp * 32;
    let mut tpl = vec![
        ("QT", ty(inp.q.elem)),
        ("DR", int(g.dr)),
        ("CHUNK", int(chunk)),
        ("RT_SG", int(rt_sg)),
        ("SINGLE", TemplateValue::Bool(single)),
        ("HAS_G", TemplateValue::Bool(inp.gate.is_some())),
        ("OutT", ty(out.elem)),
    ];
    let mut args = vec![
        Arg::Buf(inp.q),
        Arg::Buf(inp.r),
        Arg::Buf(inp.relp),
        Arg::Buf(&src.k),
        Arg::Buf(&src.v),
    ];
    if let Some(sc) = &src.scales {
        tpl.push(("QG", int(sc.group)));
        args.extend([Arg::Buf(&sc.k), Arg::Buf(&sc.v)]);
    } else {
        tpl.push(("StoreT", ty(se)));
    }
    args.extend([Arg::Buf(inp.sink), Arg::Buf(inp.gate.unwrap_or(inp.q))]);
    let kdef = match (is_q8, tree) {
        (false, None) => &DSIMD_PART,
        (true, None) => &DSIMD_PART_Q8,
        (false, Some(tr)) => {
            args.extend([
                Arg::Buf(tr.depths),
                Arg::Buf(tr.leaf_masks),
                Arg::Buf(tr.path_nodes),
                Arg::Buf(tr.path_max_depth),
            ]);
            &DSIMD_PART_TREE
        }
        (true, Some(tr)) => {
            args.extend([
                Arg::Buf(tr.depths),
                Arg::Buf(tr.leaf_masks),
                Arg::Buf(tr.path_nodes),
                Arg::Buf(tr.path_max_depth),
            ]);
            &DSIMD_PART_Q8_TREE
        }
    };
    args.extend([
        Arg::scalar_u32(pos0),
        Arg::scalar_u32(rows),
        Arg::scalar_u32(g.hq),
        Arg::scalar_u32(g.hkv),
        Arg::scalar_u32(src.cap),
        Arg::scalar_u32(src.origin),
        Arg::scalar_u32(g.window),
        Arg::scalar_u32(g.rel_len),
        Arg::scalar_f32(g.scale),
        Arg::scalar_u32(c0),
        Arg::scalar_u32(nch),
    ]);
    if let Some(tr) = tree {
        args.extend([Arg::scalar_u32(tr.max_depth), Arg::scalar_u32(tr.n_paths)]);
    }
    kdef.run(
        kit,
        batch,
        &tpl,
        &args,
        &[out],
        [
            count("attention dsimd part", u64::from(g.hkv) * u64::from(tg))?,
            if single { 1 } else { nch },
            1,
        ],
        [tg, 1, 1],
    )
}

/// Max keys packed into one `k_pack`/`v_pack` slab during NAX v2 prefill (multiple of 128 -> exact
/// TN alignment; keeps F32-KV packed slab L2/SLC-resident at ~33.5 MiB for 8 KV heads).
const NAX2_SLAB_KEYS: u32 = 4_096;

/// Launches NAX v2 decode/tree chunk partial kernel (`NAX2_PART*`) for all KV store types
/// (`F32`, `BF16`, and `Q8`). Shares exact arithmetic with [`run_nax2_prefill`] -> 0-ULP parity.
#[allow(clippy::too_many_arguments)]
fn run_nax2_part<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    src: &KvSrc<B>,
    inp: &AttnIn<'_, B>,
    pos0: u32,
    rows: u32,
    tree: Option<&crate::tree::TreeRun<'_, B>>,
    c0: u32,
    nch: u32,
    single: bool,
    out: &View<B>,
) -> Result<()> {
    let grp = g.group()?;
    let chunk = chunk_for(g.window);
    let se = src.k.elem;
    let is_q8 = src.scales.is_some();
    let split_kv = is_q8 || se == Elem::F32;
    let kvt_p = if split_kv || se == Elem::F16 {
        Elem::F16
    } else {
        Elem::BF16
    };
    let g_tg = grp.min(3);
    let g_tiles = grp.div_ceil(g_tg);
    let rows_t: u32 = if rows <= 8 { 8 } else { 16 };
    let single_row = rows == 1;
    let ntiles = rows.div_ceil(rows_t);
    let tg = g_tg * 32;
    let mut tpl = vec![
        ("SPLIT_KV", TemplateValue::Bool(split_kv)),
        ("KVT_P", ty(kvt_p)),
        ("QT", ty(inp.q.elem)),
        ("RT", ty(inp.r.elem)),
        ("CHUNK", int(chunk)),
        ("DR", int(g.dr)),
        ("G_TG", int(g_tg)),
        ("ROWS_T", int(rows_t)),
        ("SINGLE_ROW", TemplateValue::Bool(single_row)),
        ("SINGLE", TemplateValue::Bool(single)),
        ("HAS_G", TemplateValue::Bool(inp.gate.is_some())),
        ("OutT", ty(out.elem)),
    ];
    let mut args = vec![
        Arg::Buf(inp.q),
        Arg::Buf(inp.r),
        Arg::Buf(inp.relp),
        Arg::Buf(&src.k),
        Arg::Buf(&src.v),
    ];
    if let Some(sc) = &src.scales {
        tpl.push(("QG", int(sc.group)));
        args.extend([Arg::Buf(&sc.k), Arg::Buf(&sc.v)]);
    } else {
        tpl.push(("StoreT", ty(se)));
    }
    args.extend([Arg::Buf(inp.sink), Arg::Buf(inp.gate.unwrap_or(inp.q))]);
    let kdef = match (is_q8, tree) {
        (false, None) => &NAX2_PART,
        (true, None) => &NAX2_PART_Q8,
        (false, Some(tr)) => {
            args.extend([
                Arg::Buf(tr.depths),
                Arg::Buf(tr.leaf_masks),
                Arg::Buf(tr.path_nodes),
                Arg::Buf(tr.path_max_depth),
            ]);
            &NAX2_PART_TREE
        }
        (true, Some(tr)) => {
            args.extend([
                Arg::Buf(tr.depths),
                Arg::Buf(tr.leaf_masks),
                Arg::Buf(tr.path_nodes),
                Arg::Buf(tr.path_max_depth),
            ]);
            &NAX2_PART_Q8_TREE
        }
    };
    args.extend([
        Arg::scalar_u32(pos0),
        Arg::scalar_u32(rows),
        Arg::scalar_u32(g.hq),
        Arg::scalar_u32(g.hkv),
        Arg::scalar_u32(src.cap),
        Arg::scalar_u32(src.origin),
        Arg::scalar_u32(g.window),
        Arg::scalar_u32(g.rel_len),
        Arg::scalar_f32(g.scale),
        Arg::scalar_u32(c0),
        Arg::scalar_u32(nch),
    ]);
    if let Some(tr) = tree {
        args.extend([Arg::scalar_u32(tr.max_depth), Arg::scalar_u32(tr.n_paths)]);
    }
    kdef.run(
        kit,
        batch,
        &tpl,
        &args,
        &[out],
        [
            count(
                "attention nax2 part",
                u64::from(ntiles) * u64::from(g.hkv) * u64::from(g_tiles) * u64::from(tg),
            )?,
            if single { 1 } else { nch },
            1,
        ],
        [tg, 1, 1],
    )
}

/// Launches slab-fused NAX v2 cooperative 4-SG FlashAttention prefill (`TM=32, TN=128, NSG=4`)
/// over KV stores (`F32`, `BF16`, or `Q8`). Packs Q + transposed `relp_t` once, then processes KV
/// in absolute-aligned slabs of [`NAX2_SLAB_KEYS`] keys so `o_ch` stays in registers across the
/// entire slab (eliminating per-256-key DRAM `out` R+W thrash while keeping strict 0-ULP
/// chunk-split invariance).
#[allow(clippy::too_many_arguments)]
fn run_nax2_prefill<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    src: &KvSrc<B>,
    inp: &AttnIn<'_, B>,
    pos0: u32,
    rows: u32,
    se: Elem,
    oe: Elem,
    out: &View<B>,
) -> Result<()> {
    const TM: u32 = 32;
    const TN: u32 = 128;
    const NSG: u32 = 4;
    let tm = TM;
    let tn = TN;
    let nsg = NSG;
    let slab_keys = NAX2_SLAB_KEYS;
    let is_q8 = src.scales.is_some();
    let split_kv = se == Elem::F32;
    let kvt_p = if split_kv || is_q8 || se == Elem::F16 {
        Elem::F16
    } else {
        Elem::BF16
    };
    let kv_planes: u64 = if split_kv { 2 } else { 1 };
    let rows_pad = rows.div_ceil(tm) * tm;

    // 1. Pack Q [rows][hq][128] * scale -> [2][hq][rows_pad][128] F16 and relp -> [rel_len][16] PT.
    let q_pack = kit.scratch(
        batch,
        Elem::F16,
        2 * u64::from(g.hq) * u64::from(rows_pad) * 128,
    )?;
    let relp_t = kit.scratch(batch, inp.relp.elem, u64::from(g.rel_len) * 16)?;
    let qpack_n = (u64::from(rows_pad) * u64::from(g.hq) * 32).max(u64::from(g.rel_len) * 4);
    NAX2_QPACK.run(
        kit,
        batch,
        &[("QT", ty(inp.q.elem)), ("PT", ty(inp.relp.elem))],
        &[
            Arg::Buf(inp.q),
            Arg::Buf(inp.relp),
            Arg::scalar_u32(rows),
            Arg::scalar_u32(rows_pad),
            Arg::scalar_u32(g.hq),
            Arg::scalar_u32(g.dr),
            Arg::scalar_u32(g.rel_len),
            Arg::scalar_f32(g.scale),
        ],
        &[&q_pack, &relp_t],
        [count("nax2 qpack", qpack_n)?, 1, 1],
        [256, 1, 1],
    )?;

    // 2. Partition [lo_min ..= p_max] into absolute-aligned slabs of `slab_keys` keys
    // (0..slab_keys, slab_keys..2*slab_keys, ...) -> strict 0-ULP invariance across chunk splits.
    let lo_min = g.lo(pos0);
    let p_max = pos0 + rows - 1;
    let s_first = lo_min / slab_keys;
    let s_last = p_max / slab_keys;
    let multi_slab = s_last > s_first;

    let (m_buf, l_buf) = if multi_slab {
        let rh = u64::from(rows) * u64::from(g.hq);
        (
            kit.scratch(batch, Elem::F32, rh)?,
            kit.scratch(batch, Elem::F32, rh)?,
        )
    } else {
        let d = kit.scratch(batch, Elem::F32, 1)?;
        (d.clone(), d)
    };
    let work_out_opt = (oe != Elem::F32)
        .then(|| kit.scratch(batch, Elem::F32, u64::from(rows) * u64::from(g.hq) * 128))
        .transpose()?;
    let work_out = work_out_opt.as_ref().unwrap_or(out);

    let ntiles = rows.div_ceil(tm);
    let tg = nsg * 32;
    for s_idx in s_first..=s_last {
        let slab_first = s_idx == s_first;
        let slab_last = s_idx == s_last;
        let slab_lo = s_idx * slab_keys;
        let slab_hi = slab_lo + slab_keys - 1;
        let ta = lo_min.max(slab_lo);
        let tb = p_max.min(slab_hi);
        let k0 = (ta / tn) * tn;
        let n_pad = (tb - k0 + 1).div_ceil(tn) * tn;
        let kv_len = kv_planes * u64::from(g.hkv) * u64::from(n_pad) * 128;
        let k_pack = kit.scratch(batch, kvt_p, kv_len)?;
        let v_pack = kit.scratch(batch, kvt_p, kv_len)?;
        if let Some(sc) = &src.scales {
            NAX2_KVPACK_Q8.run(
                kit,
                batch,
                &[
                    ("SPLIT_KV", TemplateValue::Bool(split_kv)),
                    ("QG", int(sc.group)),
                ],
                &[
                    Arg::Buf(&src.k),
                    Arg::Buf(&src.v),
                    Arg::Buf(&sc.k),
                    Arg::Buf(&sc.v),
                    Arg::scalar_u32(k0),
                    Arg::scalar_u32(ta),
                    Arg::scalar_u32(tb),
                    Arg::scalar_u32(n_pad),
                    Arg::scalar_u32(g.hkv),
                    Arg::scalar_u32(src.cap),
                    Arg::scalar_u32(src.origin),
                ],
                &[&k_pack, &v_pack],
                [
                    count("nax2 kvpack q8", u64::from(n_pad) * u64::from(g.hkv) * 32)?,
                    1,
                    1,
                ],
                [256, 1, 1],
            )?;
        } else {
            NAX2_KVPACK.run(
                kit,
                batch,
                &[
                    ("SPLIT_KV", TemplateValue::Bool(split_kv)),
                    ("StoreT", ty(se)),
                ],
                &[
                    Arg::Buf(&src.k),
                    Arg::Buf(&src.v),
                    Arg::scalar_u32(k0),
                    Arg::scalar_u32(ta),
                    Arg::scalar_u32(tb),
                    Arg::scalar_u32(n_pad),
                    Arg::scalar_u32(g.hkv),
                    Arg::scalar_u32(src.cap),
                    Arg::scalar_u32(src.origin),
                ],
                &[&k_pack, &v_pack],
                [
                    count("nax2 kvpack", u64::from(n_pad) * u64::from(g.hkv) * 32)?,
                    1,
                    1,
                ],
                [256, 1, 1],
            )?;
        }
        NAX2_PREFILL.run(
            kit,
            batch,
            &[
                ("TM", int(tm)),
                ("TN", int(tn)),
                ("NSG", int(nsg)),
                ("SPLIT_KV", TemplateValue::Bool(split_kv)),
                ("KVT_P", ty(kvt_p)),
                ("DR", int(g.dr)),
                ("RT", ty(inp.r.elem)),
                ("PT", ty(inp.relp.elem)),
                ("GT", ty(inp.gate.unwrap_or(inp.q).elem)),
                ("HAS_G", TemplateValue::Bool(inp.gate.is_some())),
                ("SLAB_FIRST", TemplateValue::Bool(slab_first)),
                ("SLAB_LAST", TemplateValue::Bool(slab_last)),
            ],
            &[
                Arg::Buf(&q_pack),
                Arg::Buf(&k_pack),
                Arg::Buf(&v_pack),
                Arg::Buf(inp.r),
                Arg::Buf(&relp_t),
                Arg::Buf(inp.sink),
                Arg::Buf(inp.gate.unwrap_or(inp.q)),
                Arg::scalar_u32(pos0),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(rows_pad),
                Arg::scalar_u32(g.hq),
                Arg::scalar_u32(g.hkv),
                Arg::scalar_u32(g.window),
                Arg::scalar_u32(g.rel_len),
                Arg::scalar_u32(k0),
                Arg::scalar_u32(n_pad),
                Arg::scalar_u32(ta),
                Arg::scalar_u32(tb),
            ],
            &[work_out, &m_buf, &l_buf],
            [
                count("nax2 prefill", u64::from(ntiles) * u64::from(tg))?,
                g.hq,
                1,
            ],
            [tg, 1, 1],
        )?;
    }
    if let Some(wo) = &work_out_opt {
        kit.ops.cast(batch, wo, out)?;
    }
    Ok(())
}

/// Keys per chunk for full visits (`window == 0`); sliding visits (`window > 0`, <= 1024 keys) use 128 so 1-row
/// sliding decode fans out across >= 64 threadgroups instead of 8. Both decode and prefill use the exact same chunk
/// size for a given `Geometry`, preserving bit-equality.
pub const ATTN_CHUNK: u32 = 512;

/// Chunk size for `window`: 128 for sliding visits, [`ATTN_CHUNK`] for full visits.
pub const fn chunk_for(window: u32) -> u32 {
    if window > 0 { 128 } else { ATTN_CHUNK }
}
/// Most rows of a single slot's decode/verify tree step (16 for F4 tree verify, T21).
pub const MAX_DECODE_ROWS: u32 = 16;
/// Alias for [`MAX_DECODE_ROWS`]: per-slot `VerifyTree` and `attn_decode_simd` row limit.
pub const MAX_SLOT_VERIFY_ROWS: u32 = MAX_DECODE_ROWS;
/// Most total rows across all active slots in one batched decode/verify forward (`Σ r_s <= 64`).
pub const MAX_BATCH_DECODE_ROWS: u32 = 64;
/// Maximum `nch` for fused `ik_attn_combine_hfull` (keeps `part` L2-resident and avoids 1-TG serial
/// chunk folding at deep context; covers 100% of sliding visits at all context lengths since
/// window=1024 -> nch<=9, and full visits up to ctx 8192).
pub const MAX_COMBINE_HFULL_NCH: u32 = 32;

/// Number of attention chunks `nch` for a decode/tree call at `(pos0, rows, max_depth)`.
pub fn decode_nch(g: &Geometry, pos0: u32, rows: u32, max_depth: Option<u32>) -> u32 {
    let chunk = chunk_for(g.window);
    let c0 = g.lo(pos0) / chunk;
    let last = match max_depth {
        Some(md) => pos0 + md,
        None => pos0 + rows - 1,
    };
    last / chunk - c0 + 1
}

/// True when fused `decode_hfull` / `decode_tree_hfull` can replace `ik_attn_combine` + `hrnax_hfull_only`.
/// Covers `1..=MAX_COMBINE_HFULL_NCH` (`nch == 1` avoids intermediate `o` / `hrnax_hfull_only`;
/// `2..=32` folds chunks into rotated `(x_rot, c_out)` in one dispatch while keeping deep full
/// visits on parallel multi-TG `ik_attn_combine`).
pub fn can_combine_hfull(g: &Geometry, pos0: u32, rows: u32, max_depth: Option<u32>) -> bool {
    let nch = decode_nch(g, pos0, rows, max_depth);
    let k_dim = g.hq * g.hd;
    (1..=MAX_COMBINE_HFULL_NCH).contains(&nch)
        && k_dim > 0
        && k_dim <= 4096
        && k_dim.is_multiple_of(128)
        && g.hd >= 4
        && g.hd.is_power_of_two()
}
/// Most rows of one prefill call.
pub const MAX_PREFILL_ROWS: u32 = 4096;

/// One visit's attention shape.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geometry {
    /// Query heads.
    pub hq: u32,
    /// Key heads; `hq` is a multiple.
    pub hkv: u32,
    /// Head size.
    pub hd: u32,
    /// Relative-bias rank (`d_rel`).
    pub dr: u32,
    /// Distances with a bias (`rel_logits_proj` columns); 0 beyond.
    pub rel_len: u32,
    /// Sliding window (keys with `p − j < window` are visible); 0 on full visits.
    pub window: u32,
    /// Score scale, `hd^-½` (§5.4: `128^-½`).
    pub scale: f32,
}

impl Geometry {
    /// Inkling 2 Mini: 24 query heads over 8 key heads of 128, `d_rel` 16, bias over 1,024 distances, window 1,024 on
    /// sliding visits.
    pub fn inkling2_mini(sliding: bool) -> Geometry {
        Geometry {
            hq: 24,
            hkv: 8,
            hd: 128,
            dr: 16,
            rel_len: 1024,
            window: if sliding { 1024 } else { 0 },
            scale: (1.0 / 128f64.sqrt()) as f32,
        }
    }

    fn group(&self) -> Result<u32> {
        if self.hq == 0
            || self.hkv == 0
            || !self.hq.is_multiple_of(self.hkv)
            || self.hd == 0
            || self.dr == 0
            || self.rel_len == 0
            || (self.hq / self.hkv) * 32 > 1024
        {
            return Err(shape(format!("attention geometry {self:?}")));
        }
        Ok(self.hq / self.hkv)
    }

    /// The first visible key of the row at `p`.
    pub fn lo(&self, p: u32) -> u32 {
        if self.window > 0 && p + 1 > self.window {
            p + 1 - self.window
        } else {
            0
        }
    }
}

/// Where the K/V rows are: row of position `j` = `(j − origin) % cap` of `k` and `v`, each `[cap][hkv][hd]`, BF16
/// or F32, or U8 codes of the 8-bit store with their [`Q8Scales`]. The full store has `origin` 0 and `cap` its
/// capacity; a ring has `origin` 0 and `cap` its rows; the prefill staging of a sliding visit has its own origin.
pub struct KvSrc<B: Backend> {
    pub k: View<B>,
    pub v: View<B>,
    pub cap: u32,
    pub origin: u32,
    /// The 8-bit store's scales (`k` and `v` are then U8 int8 codes); `None` for a float store.
    pub scales: Option<Q8Scales<B>>,
}

/// The scales of an 8-bit K/V source (T17b, §6.1): F32, one per `group` consecutive values of the flat
/// `[cap][hkv][hd]` layout; the value of code `c` at flat index `e` is `float(c as i8) · scale[e / group]`.
pub struct Q8Scales<B: Backend> {
    pub k: View<B>,
    pub v: View<B>,
    pub group: u32,
}

impl<B: Backend> Clone for Q8Scales<B> {
    fn clone(&self) -> Self {
        Q8Scales {
            k: self.k.clone(),
            v: self.v.clone(),
            group: self.group,
        }
    }
}

impl<B: Backend> Clone for KvSrc<B> {
    fn clone(&self) -> Self {
        KvSrc {
            k: self.k.clone(),
            v: self.v.clone(),
            cap: self.cap,
            origin: self.origin,
            scales: self.scales.clone(),
        }
    }
}

/// The per-row inputs of one call (shapes in the module doc).
pub struct AttnIn<'a, B: Backend> {
    pub q: &'a View<B>,
    pub r: &'a View<B>,
    /// `[dr][rel_len]`.
    pub relp: &'a View<B>,
    pub sink: &'a View<B>,
    pub gate: Option<&'a View<B>>,
}

/// Tiles of the prefill form: query rows per threadgroup and keys scored at once. Neither changes a bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tiles {
    /// Rows per threadgroup; `rows · (hq / hkv) ≤ 32`.
    pub rows: u32,
    /// Keys scored at once: 8, 16 or 32.
    pub keys: u32,
}

impl Tiles {
    /// The default: 8 rows (10 when the group is 3 would also fit), 32 keys.
    pub const DEFAULT: Tiles = Tiles { rows: 8, keys: 32 };
}

/// What both forms check: types and lengths, and that every visible key lies in the source's window.
fn check<B: Backend>(
    g: &Geometry,
    src: &KvSrc<B>,
    inp: &AttnIn<'_, B>,
    pos0: u32,
    rows: u32,
    out: &View<B>,
) -> Result<(Elem, Elem)> {
    g.group()?;
    let (hq, hd) = (u64::from(g.hq), u64::from(g.hd));
    let n = u64::from(rows);
    float("q", inp.q, n * hq * hd)?;
    float("r", inp.r, n * hq * u64::from(g.dr))?;
    float("relp", inp.relp, u64::from(g.dr) * u64::from(g.rel_len))?;
    float("sink", inp.sink, n * hq)?;
    if let Some(gt) = inp.gate {
        float("gate", gt, n * hq * hd)?;
    }
    let oe = float("out", out, n * hq * hd)?;
    if !matches!(oe, Elem::BF16 | Elem::F32) {
        return Err(ops::OpsError::BadType {
            what: "out",
            elem: oe,
        });
    }
    let se = src.k.elem;
    let len = u64::from(src.cap) * u64::from(g.hkv) * hd;
    match &src.scales {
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
    exact("k", &src.k, se, len)?;
    exact("v", &src.v, se, len)?;
    let last = u64::from(pos0) + n - 1;
    if rows == 0 || last > u64::from(u32::MAX) - u64::from(ATTN_CHUNK) {
        return Err(shape(format!("attention of {rows} rows at {pos0}")));
    }
    let first = g.lo(pos0);
    if first < src.origin || last - u64::from(first) + 1 > u64::from(src.cap) {
        return Err(shape(format!(
            "attention at {pos0}+{rows} reads keys {first}..={last}; the source holds {} rows from {}",
            src.cap, src.origin
        )));
    }
    Ok((se, oe))
}

/// The decode-rows form: `rows` (1–16) consecutive rows at `pos0 ..`; `out` `[rows][hq][hd]` BF16 or F32. Two
/// launches: chunk partials (one threadgroup per row, key head and chunk), then their fold.
#[allow(clippy::too_many_arguments)]
pub fn decode<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    src: &KvSrc<B>,
    inp: &AttnIn<'_, B>,
    pos0: u32,
    rows: u32,
    out: &View<B>,
) -> Result<()> {
    decode_tiled(kit, batch, g, src, inp, pos0, rows, 32, out)
}

/// Decode (chain or branching tree) with fused `ik_attn_combine_hfull` writing HR-NAX `o_proj` rotated
/// `(x_rot [rows, hq*hd] F16, c_out [rows] F32)` directly (requires `can_combine_hfull`).
/// 0-ULP bit-identical to `decode`/`decode_tree` followed by `hrnax_hfull_only`.
#[allow(clippy::too_many_arguments)]
pub fn decode_with_hfull<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    src: &KvSrc<B>,
    inp: &AttnIn<'_, B>,
    pos0: u32,
    rows: u32,
    tree: Option<&crate::tree::TreeRun<'_, B>>,
    su_inv: &View<B>,
    x_rot: &View<B>,
    c_out: &View<B>,
) -> Result<()> {
    if !(1..=MAX_DECODE_ROWS).contains(&rows) {
        return Err(shape(format!("decode_with_hfull of {rows} rows")));
    }
    let k_dim = g.hq * g.hd;
    let max_depth = tree.map(|t| t.max_depth);
    if !can_combine_hfull(g, pos0, rows, max_depth) {
        return Err(shape(format!(
            "decode_with_hfull unsupported geometry/nch: {g:?} pos0={pos0} rows={rows}"
        )));
    }
    exact("su_inv", su_inv, Elem::F16, u64::from(k_dim))?;
    exact(
        "x_rot",
        x_rot,
        Elem::F16,
        u64::from(rows) * u64::from(k_dim),
    )?;
    exact("c_out", c_out, Elem::F32, u64::from(rows))?;
    let grp = g.group()?;
    let chunk = chunk_for(g.window);
    let c0 = g.lo(pos0) / chunk;
    let nch = decode_nch(g, pos0, rows, max_depth);
    let se = src.k.elem;
    let path = choose_decode_attn_path(kit, g, src, rows)?;

    let plen = u64::from(rows) * u64::from(g.hq) * u64::from(nch) * (u64::from(g.hd) + 2);
    let part = kit.scratch(batch, Elem::F32, plen)?;

    match path {
        DecodeAttnPath::DecodeSimd => {
            run_decode_simd(
                kit, batch, g, src, inp, pos0, rows, tree, c0, nch, false, &part,
            )?;
        }
        DecodeAttnPath::Nax2 => {
            run_nax2_part(
                kit, batch, g, src, inp, pos0, rows, tree, c0, nch, false, &part,
            )?;
        }
        DecodeAttnPath::Fallback => {
            let mut tpl = vec![
                ("HD", int(g.hd)),
                ("DR", int(g.dr)),
                ("KT", int(32)),
                ("CHUNK", int(chunk)),
                ("SINGLE", TemplateValue::Bool(false)),
                ("HAS_G", TemplateValue::Bool(inp.gate.is_some())),
                ("OutT", ty(Elem::F32)),
            ];
            let mut args = vec![
                Arg::Buf(inp.q),
                Arg::Buf(inp.r),
                Arg::Buf(inp.relp),
                Arg::Buf(&src.k),
                Arg::Buf(&src.v),
            ];
            let kdef = match (&src.scales, tree.is_some()) {
                (None, false) => {
                    tpl.push(("StoreT", ty(se)));
                    &PART
                }
                (None, true) => {
                    tpl.push(("StoreT", ty(se)));
                    &PART_TREE
                }
                (Some(sc), false) => {
                    args.extend([Arg::Buf(&sc.k), Arg::Buf(&sc.v)]);
                    tpl.push(("QG", int(sc.group)));
                    &PART_Q8
                }
                (Some(sc), true) => {
                    args.extend([Arg::Buf(&sc.k), Arg::Buf(&sc.v)]);
                    tpl.push(("QG", int(sc.group)));
                    &PART_Q8_TREE
                }
            };
            args.extend([Arg::Buf(inp.sink), Arg::Buf(inp.gate.unwrap_or(inp.q))]);
            if let Some(tr) = tree {
                args.extend([
                    Arg::Buf(tr.depths),
                    Arg::Buf(tr.leaf_masks),
                    Arg::Buf(tr.path_nodes),
                    Arg::Buf(tr.path_max_depth),
                ]);
            }
            let rt = rows.min((1024 / (grp * 32)).max(1)).min(4);
            args.extend([
                Arg::scalar_u32(pos0),
                Arg::scalar_u32(rows),
                Arg::scalar_u32(g.hq),
                Arg::scalar_u32(g.hkv),
                Arg::scalar_u32(src.cap),
                Arg::scalar_u32(src.origin),
                Arg::scalar_u32(g.window),
                Arg::scalar_u32(g.rel_len),
                Arg::scalar_f32(g.scale),
                Arg::scalar_u32(c0),
                Arg::scalar_u32(nch),
                Arg::scalar_u32(rt),
            ]);
            if let Some(tr) = tree {
                args.extend([Arg::scalar_u32(tr.max_depth), Arg::scalar_u32(tr.n_paths)]);
            }
            let ntiles = rows.div_ceil(rt);
            let tg_part = rt * grp * 32;
            kdef.run(
                kit,
                batch,
                &tpl,
                &args,
                &[&part],
                [
                    count(
                        "attention part hfull",
                        u64::from(ntiles) * u64::from(g.hkv) * u64::from(tg_part),
                    )?,
                    nch,
                    1,
                ],
                [tg_part, 1, 1],
            )?;
        }
    }

    let num_sgs = k_dim / 128;
    let tg = num_sgs * 32;
    COMBINE_HFULL.run(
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
            Arg::Buf(&part),
            Arg::Buf(inp.sink),
            Arg::Buf(inp.gate.unwrap_or(inp.q)),
            Arg::Buf(su_inv),
            Arg::scalar_u32(nch),
        ],
        &[x_rot, c_out],
        [
            count("attention combine hfull", u64::from(rows) * u64::from(tg))?,
            1,
            1,
        ],
        [tg, 1, 1],
    )
}

#[allow(clippy::too_many_arguments)]
fn run_combine<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    part: &View<B>,
    inp: &AttnIn<'_, B>,
    rows: u32,
    nch: u32,
    oe: Elem,
    out: &View<B>,
) -> Result<()> {
    let nsg = if g.hd == 128 && nch >= 64 { 8u32 } else { 1u32 };
    let tg = nsg * 32;
    COMBINE.run(
        kit,
        batch,
        &[
            ("HD", int(g.hd)),
            ("NSG", int(nsg)),
            ("OutT", ty(oe)),
            ("HAS_G", TemplateValue::Bool(inp.gate.is_some())),
        ],
        &[
            Arg::Buf(part),
            Arg::Buf(inp.sink),
            Arg::Buf(inp.gate.unwrap_or(inp.q)),
            Arg::scalar_u32(nch),
        ],
        &[out],
        [
            count(
                "attention combine",
                u64::from(rows) * u64::from(g.hq) * u64::from(tg),
            )?,
            1,
            1,
        ],
        [tg, 1, 1],
    )
}

/// Tree-verify decode form for `1..=16` rows arranged in a [`crate::tree::TreeRun`] at root position `pos0`.
/// Bit-identical (0 ULP) to running each branch 1 token at a time and to [`prefill`] across chunk and tile
/// boundaries (EI-D8, EI-D10, T21).
#[allow(clippy::too_many_arguments)]
pub fn decode_tree<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    src: &KvSrc<B>,
    inp: &AttnIn<'_, B>,
    pos0: u32,
    rows: u32,
    tree: &crate::tree::TreeRun<'_, B>,
    out: &View<B>,
) -> Result<()> {
    if !(1..=MAX_DECODE_ROWS).contains(&rows) {
        return Err(shape(format!("decode tree attention of {rows} rows")));
    }
    let (se, oe) = check(g, src, inp, pos0, rows, out)?;
    let grp = g.group()?;
    let chunk = chunk_for(g.window);
    let c0 = g.lo(pos0) / chunk;
    let nch = (pos0 + tree.max_depth) / chunk - c0 + 1;
    let single = nch == 1;
    let path = choose_decode_attn_path(kit, g, src, rows)?;
    if path != DecodeAttnPath::Fallback {
        if single {
            return match path {
                DecodeAttnPath::DecodeSimd => run_decode_simd(
                    kit,
                    batch,
                    g,
                    src,
                    inp,
                    pos0,
                    rows,
                    Some(tree),
                    c0,
                    nch,
                    true,
                    out,
                ),
                DecodeAttnPath::Nax2 => run_nax2_part(
                    kit,
                    batch,
                    g,
                    src,
                    inp,
                    pos0,
                    rows,
                    Some(tree),
                    c0,
                    nch,
                    true,
                    out,
                ),
                DecodeAttnPath::Fallback => unreachable!(),
            };
        }
        let plen = u64::from(rows) * u64::from(g.hq) * u64::from(nch) * (u64::from(g.hd) + 2);
        let part = kit.scratch(batch, Elem::F32, plen)?;
        match path {
            DecodeAttnPath::DecodeSimd => {
                run_decode_simd(
                    kit,
                    batch,
                    g,
                    src,
                    inp,
                    pos0,
                    rows,
                    Some(tree),
                    c0,
                    nch,
                    false,
                    &part,
                )?;
            }
            DecodeAttnPath::Nax2 => {
                run_nax2_part(
                    kit,
                    batch,
                    g,
                    src,
                    inp,
                    pos0,
                    rows,
                    Some(tree),
                    c0,
                    nch,
                    false,
                    &part,
                )?;
            }
            DecodeAttnPath::Fallback => unreachable!(),
        }
        return run_combine(kit, batch, g, &part, inp, rows, nch, oe, out);
    }
    let rt = rows.min((1024 / (grp * 32)).max(1)).min(4);
    let ntiles = rows.div_ceil(rt);
    let tg = rt * grp * 32;
    let mut tpl = vec![
        ("HD", int(g.hd)),
        ("DR", int(g.dr)),
        ("CHUNK", int(chunk)),
        ("SINGLE", TemplateValue::Bool(single)),
        ("HAS_G", TemplateValue::Bool(inp.gate.is_some())),
        ("OutT", ty(if single { oe } else { Elem::F32 })),
    ];
    let mut args = vec![
        Arg::Buf(inp.q),
        Arg::Buf(inp.r),
        Arg::Buf(inp.relp),
        Arg::Buf(&src.k),
        Arg::Buf(&src.v),
    ];
    let kdef = match &src.scales {
        None => {
            tpl.push(("StoreT", ty(se)));
            &PART_TREE
        }
        Some(sc) => {
            args.extend([Arg::Buf(&sc.k), Arg::Buf(&sc.v)]);
            tpl.push(("QG", int(sc.group)));
            &PART_Q8_TREE
        }
    };
    args.extend([
        Arg::Buf(inp.sink),
        Arg::Buf(inp.gate.unwrap_or(inp.q)),
        Arg::Buf(tree.depths),
        Arg::Buf(tree.leaf_masks),
        Arg::Buf(tree.path_nodes),
        Arg::Buf(tree.path_max_depth),
        Arg::scalar_u32(pos0),
        Arg::scalar_u32(rows),
        Arg::scalar_u32(g.hq),
        Arg::scalar_u32(g.hkv),
        Arg::scalar_u32(src.cap),
        Arg::scalar_u32(src.origin),
        Arg::scalar_u32(g.window),
        Arg::scalar_u32(g.rel_len),
        Arg::scalar_f32(g.scale),
        Arg::scalar_u32(c0),
        Arg::scalar_u32(nch),
        Arg::scalar_u32(rt),
        Arg::scalar_u32(tree.max_depth),
        Arg::scalar_u32(tree.n_paths),
    ]);
    if single {
        return kdef.run(
            kit,
            batch,
            &tpl,
            &args,
            &[out],
            [
                count(
                    "attention part tree",
                    u64::from(ntiles) * u64::from(g.hkv) * u64::from(tg),
                )?,
                1,
                1,
            ],
            [tg, 1, 1],
        );
    }
    let plen = u64::from(rows) * u64::from(g.hq) * u64::from(nch) * (u64::from(g.hd) + 2);
    let part = kit.scratch(batch, Elem::F32, plen)?;
    kdef.run(
        kit,
        batch,
        &tpl,
        &args,
        &[&part],
        [
            count(
                "attention part tree",
                u64::from(ntiles) * u64::from(g.hkv) * u64::from(tg),
            )?,
            nch,
            1,
        ],
        [tg, 1, 1],
    )?;
    run_combine(kit, batch, g, &part, inp, rows, nch, oe, out)
}

/// [`decode`] with `key_tile` keys scored at once (8, 16 or 32; the bytes do not change).
#[allow(clippy::too_many_arguments)]
pub fn decode_tiled<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    src: &KvSrc<B>,
    inp: &AttnIn<'_, B>,
    pos0: u32,
    rows: u32,
    key_tile: u32,
    out: &View<B>,
) -> Result<()> {
    if !(1..=MAX_DECODE_ROWS).contains(&rows) || ![8, 16, 32].contains(&key_tile) {
        return Err(shape(format!(
            "decode attention of {rows} rows, key tile {key_tile}"
        )));
    }
    let (se, oe) = check(g, src, inp, pos0, rows, out)?;
    let grp = g.group()?;
    let chunk = chunk_for(g.window);
    let c0 = g.lo(pos0) / chunk;
    let nch = (pos0 + rows - 1) / chunk - c0 + 1;
    let single = nch == 1;
    let path = choose_decode_attn_path(kit, g, src, rows)?;
    if path != DecodeAttnPath::Fallback {
        if single {
            return match path {
                DecodeAttnPath::DecodeSimd => run_decode_simd(
                    kit, batch, g, src, inp, pos0, rows, None, c0, nch, true, out,
                ),
                DecodeAttnPath::Nax2 => run_nax2_part(
                    kit, batch, g, src, inp, pos0, rows, None, c0, nch, true, out,
                ),
                DecodeAttnPath::Fallback => unreachable!(),
            };
        }
        let plen = u64::from(rows) * u64::from(g.hq) * u64::from(nch) * (u64::from(g.hd) + 2);
        let part = kit.scratch(batch, Elem::F32, plen)?;
        match path {
            DecodeAttnPath::DecodeSimd => {
                run_decode_simd(
                    kit, batch, g, src, inp, pos0, rows, None, c0, nch, false, &part,
                )?;
            }
            DecodeAttnPath::Nax2 => {
                run_nax2_part(
                    kit, batch, g, src, inp, pos0, rows, None, c0, nch, false, &part,
                )?;
            }
            DecodeAttnPath::Fallback => unreachable!(),
        }
        return run_combine(kit, batch, g, &part, inp, rows, nch, oe, out);
    }
    // Tile up to 4 decode rows per threadgroup (bounded by 32 simdgroups/TG) so multi-row verify shares K/V loads.
    let rt = rows.min(4).min(32 / grp).max(1);
    let ntiles = rows.div_ceil(rt);
    let tg = rt * grp * 32;
    let mut args = vec![
        Arg::Buf(inp.q),
        Arg::Buf(inp.r),
        Arg::Buf(inp.relp),
        Arg::Buf(&src.k),
        Arg::Buf(&src.v),
    ];
    let mut tpl = vec![
        ("HD", int(g.hd)),
        ("DR", int(g.dr)),
        ("KT", int(key_tile)),
        ("CHUNK", int(chunk)),
        ("SINGLE", TemplateValue::Bool(single)),
        ("HAS_G", TemplateValue::Bool(inp.gate.is_some())),
        ("OutT", ty(if single { oe } else { Elem::F32 })),
    ];
    let kdef = match &src.scales {
        None => {
            tpl.push(("StoreT", ty(se)));
            &PART
        }
        Some(sc) => {
            args.extend([Arg::Buf(&sc.k), Arg::Buf(&sc.v)]);
            tpl.push(("QG", int(sc.group)));
            &PART_Q8
        }
    };
    args.extend([
        Arg::Buf(inp.sink),
        Arg::Buf(inp.gate.unwrap_or(inp.q)),
        Arg::scalar_u32(pos0),
        Arg::scalar_u32(rows),
        Arg::scalar_u32(g.hq),
        Arg::scalar_u32(g.hkv),
        Arg::scalar_u32(src.cap),
        Arg::scalar_u32(src.origin),
        Arg::scalar_u32(g.window),
        Arg::scalar_u32(g.rel_len),
        Arg::scalar_f32(g.scale),
        Arg::scalar_u32(c0),
        Arg::scalar_u32(nch),
        Arg::scalar_u32(rt),
    ]);
    if single {
        return kdef.run(
            kit,
            batch,
            &tpl,
            &args,
            &[out],
            [
                count(
                    "attention part",
                    u64::from(ntiles) * u64::from(g.hkv) * u64::from(tg),
                )?,
                1,
                1,
            ],
            [tg, 1, 1],
        );
    }
    let plen = u64::from(rows) * u64::from(g.hq) * u64::from(nch) * (u64::from(g.hd) + 2);
    let part = kit.scratch(batch, Elem::F32, plen)?;
    kdef.run(
        kit,
        batch,
        &tpl,
        &args,
        &[&part],
        [
            count(
                "attention part",
                u64::from(ntiles) * u64::from(g.hkv) * u64::from(tg),
            )?,
            nch,
            1,
        ],
        [tg, 1, 1],
    )?;
    run_combine(kit, batch, g, &part, inp, rows, nch, oe, out)
}

/// The prefill tiled form: `rows` (1–4,096) consecutive rows at `pos0 ..` with [`Tiles::DEFAULT`].
#[allow(clippy::too_many_arguments)]
pub fn prefill<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    src: &KvSrc<B>,
    inp: &AttnIn<'_, B>,
    pos0: u32,
    rows: u32,
    out: &View<B>,
) -> Result<()> {
    let grp = g.group()?;
    let t = Tiles {
        rows: Tiles::DEFAULT.rows.min(32 / grp).max(1),
        ..Tiles::DEFAULT
    };
    prefill_tiled(kit, batch, g, src, inp, pos0, rows, t, out)
}

/// [`prefill`] with explicit tiles (the bytes do not change).
#[allow(clippy::too_many_arguments)]
pub fn prefill_tiled<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    src: &KvSrc<B>,
    inp: &AttnIn<'_, B>,
    pos0: u32,
    rows: u32,
    tiles: Tiles,
    out: &View<B>,
) -> Result<()> {
    let grp = g.group()?;
    if !(1..=MAX_PREFILL_ROWS).contains(&rows)
        || tiles.rows == 0
        || tiles.rows * grp > 32
        || ![8, 16, 32].contains(&tiles.keys)
    {
        return Err(shape(format!(
            "prefill attention of {rows} rows, tiles {tiles:?}"
        )));
    }
    let (se, oe) = check(g, src, inp, pos0, rows, out)?;
    let chunk = chunk_for(g.window);
    if kit.has_nax() && g.hd == 128 && g.dr <= 16 && grp <= 16 {
        return run_nax2_prefill(kit, batch, g, src, inp, pos0, rows, se, oe, out);
    }
    let ntiles = rows.div_ceil(tiles.rows);
    let tg = tiles.rows * grp * 32;
    let mut tpl = vec![
        ("HD", int(g.hd)),
        ("DR", int(g.dr)),
        ("KT", int(tiles.keys)),
        ("CHUNK", int(chunk)),
        ("OutT", ty(oe)),
        ("HAS_G", TemplateValue::Bool(inp.gate.is_some())),
    ];
    let mut args = vec![
        Arg::Buf(inp.q),
        Arg::Buf(inp.r),
        Arg::Buf(inp.relp),
        Arg::Buf(&src.k),
        Arg::Buf(&src.v),
    ];
    let kdef = match &src.scales {
        None => {
            tpl.push(("StoreT", ty(se)));
            &PREFILL
        }
        Some(sc) => {
            args.extend([Arg::Buf(&sc.k), Arg::Buf(&sc.v)]);
            tpl.push(("QG", int(sc.group)));
            &PREFILL_Q8
        }
    };
    args.extend([
        Arg::Buf(inp.sink),
        Arg::Buf(inp.gate.unwrap_or(inp.q)),
        Arg::scalar_u32(pos0),
        Arg::scalar_u32(rows),
        Arg::scalar_u32(g.hq),
        Arg::scalar_u32(g.hkv),
        Arg::scalar_u32(src.cap),
        Arg::scalar_u32(src.origin),
        Arg::scalar_u32(g.window),
        Arg::scalar_u32(g.rel_len),
        Arg::scalar_f32(g.scale),
        Arg::scalar_u32(tiles.rows),
    ]);
    kdef.run(
        kit,
        batch,
        &tpl,
        &args,
        &[out],
        [
            count("prefill attention", u64::from(ntiles) * u64::from(tg))?,
            g.hkv,
            1,
        ],
        [tg, 1, 1],
    )
}
