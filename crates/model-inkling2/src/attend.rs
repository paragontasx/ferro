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

use gpu_rt::{Arg, Backend, BufKind, Elem, PipelineHints, TemplateValue, View};

use crate::gpu::{K, Kit, Result, count, exact, float, int, shape, ty};

pub(crate) const COMMON: &str = include_str!("../msl/attn_common.metal");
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
pub(crate) const NAX2_PACK_HDR: &str = "#pragma clang fp contract(off)\n";
const NAX2_PACK_HDR_Q8: &str = "#define IK_Q8 1\n#pragma clang fp contract(off)\n";
const NAX2_PACK_HDR_Q8_RAW: &str = "#define IK_KVPACK_Q8_RAW 1\n#pragma clang fp contract(off)\n";
macro_rules! nax2_hdr {
    ($($prefix:literal),*) => {
        concat!(
            $($prefix,)*
            "#pragma clang fp contract(off)\n",
            "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n",
            "using namespace mpp::tensor_ops;\n",
            "inline uint ik_nax2_lo(uint p, uint window) {\n",
            "  return (window > 0u && p + 1u > window) ? p + 1u - window : 0u;\n",
            "}\n",
            "inline half4 ik_nax2_unpack_i8x4(uint u) {\n",
            "  const char4 c = as_type<char4>(u);\n",
            "  return half4(half(c.x), half(c.y), half(c.z), half(c.w));\n",
            "}\n",
            "inline void ik_nax2_pow2_scale(float w_max, thread float& vs_r, thread float& inv_vs) {\n",
            "  if (w_max == 0.0f) {\n",
            "    vs_r = 0.0f;\n",
            "    inv_vs = 0.0f;\n",
            "  } else {\n",
            "    const uint wb = as_type<uint>(w_max) & 0x7f800000u;\n",
            "    if (wb == 0u) {\n",
            "      vs_r = as_type<float>(0x00800000u);\n",
            "      inv_vs = as_type<float>(0x7e800000u);\n",
            "    } else if (wb <= 0x7e800000u) {\n",
            "      vs_r = as_type<float>(wb);\n",
            "      inv_vs = as_type<float>(0x7f000000u - wb);\n",
            "    } else if (wb == 0x7f000000u) {\n",
            "      vs_r = as_type<float>(0x7e800000u);\n",
            "      inv_vs = as_type<float>(0x00800000u);\n",
            "    } else {\n",
            "      vs_r = 1.0f;\n",
            "      inv_vs = 1.0f;\n",
            "    }\n",
            "  }\n",
            "}\n",
        )
    };
}
const NAX2_HDR: &str = nax2_hdr!();
const NAX2_HDR_PREFILL_Q8_INT8: &str = nax2_hdr!("#define IK_PREFILL_Q8_INT8 1\n");
const NAX2_HDR_Q8: &str = nax2_hdr!("#define IK_Q8 1\n");
const NAX2_HDR_TREE: &str = nax2_hdr!("#define IK_TREE 1\n");
const NAX2_HDR_Q8_TREE: &str = nax2_hdr!("#define IK_Q8 1\n#define IK_TREE 1\n");
const NAX2_HDR_Q8_SHARED: &str = nax2_hdr!("#define IK_Q8 1\n#define IK_SHARED_PREFIX 1\n");
pub(crate) const NAX2_HDR_Q8_COOP: &str = nax2_hdr!("#define IK_Q8 1\n#define IK_Q8_COOP 1\n");
pub(crate) const NAX2_HDR_Q8_COOP_TREE: &str =
    nax2_hdr!("#define IK_Q8 1\n#define IK_Q8_COOP 1\n#define IK_TREE 1\n");
const NAX2_HDR_Q8_COOP_SHARED: &str =
    nax2_hdr!("#define IK_Q8 1\n#define IK_Q8_COOP 1\n#define IK_SHARED_PREFIX 1\n");
const NAX2_Q8_QPACK_BODY: &str = "\
const uint idx4 = thread_position_in_grid.x;\n\
const uint total4 = uint(hkv) * uint(m_pad) * 32u;\n\
if (idx4 >= total4) return;\n\
const uint d4 = (idx4 & 31u) * 4u;\n\
const uint km = idx4 >> 5u;\n\
const uint m = km % uint(m_pad);\n\
const uint kvh = km / uint(m_pad);\n\
const uint G = uint(hq) / uint(hkv);\n\
const uint row = m / G;\n\
const uint h_in_g = m - row * G;\n\
const size_t dst = (size_t(kvh) * size_t(m_pad) + size_t(m)) * 128u + d4;\n\
if constexpr (Q_SPLIT) {\n\
  half4 qh = half4(0.0h);\n\
  half4 ql = half4(0.0h);\n\
  if (row < uint(rows)) {\n\
    const uint h = kvh * G + h_in_g;\n\
    const size_t qo = (size_t(row) * uint(hq) + h) * 128u + d4;\n\
    const vec<QT, 4> qv = *(const device vec<QT, 4>*)(q + qo);\n\
    const float4 qf = float4(float(qv.x), float(qv.y), float(qv.z), float(qv.w)) * scale;\n\
    qh = half4(qf);\n\
    const float4 qhf = float4(qh);\n\
    ql = half4(metal::select(qf - qhf, float4(0.0f), !metal::isfinite(qhf)));\n\
  }\n\
  const size_t plane = size_t(hkv) * size_t(m_pad) * 128u;\n\
  *(device half4*)(q_pack + dst) = qh;\n\
  *(device half4*)(q_pack + plane + dst) = ql;\n\
} else {\n\
  half4 qh = half4(0.0h);\n\
  if (row < uint(rows)) {\n\
    const uint h = kvh * G + h_in_g;\n\
    const size_t qo = (size_t(row) * uint(hq) + h) * 128u + d4;\n\
    const vec<QT, 4> qv = *(const device vec<QT, 4>*)(q + qo);\n\
    qh = half4(half(qv.x), half(qv.y), half(qv.z), half(qv.w));\n\
  }\n\
  *(device half4*)(q_pack + dst) = qh;\n\
}\n";
const NAX2_Q8_QPACK: K = K {
    name: "ik_attn_nax2_q8_qpack",
    header: NAX2_PACK_HDR,
    body: NAX2_Q8_QPACK_BODY,
    inputs: &["q", "rows", "m_pad", "hq", "hkv", "scale"],
    outputs: &["q_pack"],
};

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
const NAX2_KVPACK_Q8_RAW: K = K {
    name: "ik_attn_nax2_kvpack_q8_raw",
    header: NAX2_PACK_HDR_Q8_RAW,
    body: include_str!("../msl/attn_nax_v2_kvpack.metal"),
    inputs: &[
        "ks", "vs", "ksc", "vsc", "k0", "ta", "tb", "n_pad", "hkv", "cap", "origin", "scale",
    ],
    outputs: &["k_pack", "v_pack", "ksc_pack", "vsc_pack"],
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
const NAX2_PREFILL_Q8_INT8: K = K {
    name: "ik_attn_nax2_prefill_q8_int8",
    header: NAX2_HDR_PREFILL_Q8_INT8,
    body: include_str!("../msl/attn_nax_v2_prefill.metal"),
    inputs: &[
        "q_pack", "k_pack", "v_pack", "ksc_pack", "vsc_pack", "r", "relp_t", "sink", "gate",
        "pos0", "rows", "rows_pad", "hq", "hkv", "window", "rel_len", "k0", "n_pad", "slab_ta",
        "slab_tb",
    ],
    outputs: &["out", "m_buf", "l_buf"],
};
const NAX2_PART: K = K {
    name: "ik_attn_nax2_part",
    header: NAX2_HDR,
    body: include_str!("../msl/attn_nax_v2_part.metal"),
    inputs: &[
        "q",
        "r",
        "relp",
        "ks",
        "vs",
        "sink",
        "gate",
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
        "key_start",
    ],
    outputs: &["part"],
};
const NAX2_PART_Q8: K = K {
    name: "ik_attn_nax2_part_q8",
    header: NAX2_HDR_Q8,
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
        "key_start",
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
        "key_start",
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
        "key_start",
        "max_depth",
        "n_paths",
    ],
    outputs: &["part"],
};
const NAX2_PART_Q8_SHARED: K = K {
    name: "ik_attn_nax2_part_q8_shared",
    header: NAX2_HDR_Q8_SHARED,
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
        "row_pos",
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
        "key_start",
        "key_end",
    ],
    outputs: &["part"],
};
const NAX2_PART_Q8_COOP: K = K {
    name: "ik_attn_nax2_part_q8_coop",
    header: NAX2_HDR_Q8_COOP,
    body: include_str!("../msl/attn_nax_v2_part.metal"),
    inputs: &[
        "q_pack",
        "r",
        "relp",
        "ks",
        "vs",
        "ksc",
        "vsc",
        "sink",
        "gate",
        "pos0",
        "rows",
        "m_pad",
        "hq",
        "hkv",
        "cap",
        "origin",
        "window",
        "rel_len",
        "scale",
        "c0",
        "nch",
        "key_start",
    ],
    outputs: &["part"],
};
const NAX2_PART_Q8_COOP_TREE: K = K {
    name: "ik_attn_nax2_part_q8_coop_tree",
    header: NAX2_HDR_Q8_COOP_TREE,
    body: include_str!("../msl/attn_nax_v2_part.metal"),
    inputs: &[
        "q_pack",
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
        "m_pad",
        "hq",
        "hkv",
        "cap",
        "origin",
        "window",
        "rel_len",
        "scale",
        "c0",
        "nch",
        "key_start",
        "max_depth",
        "n_paths",
    ],
    outputs: &["part"],
};
const NAX2_PART_Q8_COOP_SHARED: K = K {
    name: "ik_attn_nax2_part_q8_coop_shared",
    header: NAX2_HDR_Q8_COOP_SHARED,
    body: include_str!("../msl/attn_nax_v2_part.metal"),
    inputs: &[
        "q_pack",
        "r",
        "relp",
        "ks",
        "vs",
        "ksc",
        "vsc",
        "sink",
        "gate",
        "row_pos",
        "rows",
        "m_pad",
        "hq",
        "hkv",
        "cap",
        "origin",
        "window",
        "rel_len",
        "scale",
        "c0",
        "nch",
        "key_start",
        "key_end",
    ],
    outputs: &["part"],
};

pub(crate) const DSIMD_HDR: &str = include_str!("../msl/attn_decode_simd_hdr.metal");
const DSIMD_HDR_Q8: &str = concat!(
    "#define IK_Q8 1\n",
    include_str!("../msl/attn_decode_simd_hdr.metal")
);
pub(crate) const DSIMD_HDR_TREE: &str = concat!(
    "#define IK_TREE 1\n",
    include_str!("../msl/attn_decode_simd_hdr.metal")
);
const DSIMD_HDR_Q8_TREE: &str = concat!(
    "#define IK_Q8 1\n#define IK_TREE 1\n",
    include_str!("../msl/attn_decode_simd_hdr.metal")
);

const DSIMD_HDR_SHARED: &str = concat!(
    "#define IK_SHARED_PREFIX 1\n",
    include_str!("../msl/attn_decode_simd_hdr.metal")
);
const DSIMD_HDR_Q8_SHARED: &str = concat!(
    "#define IK_Q8 1\n#define IK_SHARED_PREFIX 1\n",
    include_str!("../msl/attn_decode_simd_hdr.metal")
);

const DSIMD_PART: K = K {
    name: "ik_attn_dsimd_part",
    header: DSIMD_HDR,
    body: include_str!("../msl/attn_decode_simd.metal"),
    inputs: &[
        "q",
        "r",
        "relp",
        "ks",
        "vs",
        "sink",
        "gate",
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
        "key_start",
    ],
    outputs: &["part"],
};
const DSIMD_PART_Q8: K = K {
    name: "ik_attn_dsimd_part_q8",
    header: DSIMD_HDR_Q8,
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
        "key_start",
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
        "key_start",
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
        "key_start",
        "max_depth",
        "n_paths",
    ],
    outputs: &["part"],
};
const DSIMD_PART_SHARED: K = K {
    name: "ik_attn_dsimd_part_shared",
    header: DSIMD_HDR_SHARED,
    body: include_str!("../msl/attn_decode_simd.metal"),
    inputs: &[
        "q",
        "r",
        "relp",
        "ks",
        "vs",
        "sink",
        "gate",
        "row_pos",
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
        "key_start",
        "key_end",
    ],
    outputs: &["part"],
};
const DSIMD_PART_Q8_SHARED: K = K {
    name: "ik_attn_dsimd_part_q8_shared",
    header: DSIMD_HDR_Q8_SHARED,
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
        "row_pos",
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
        "key_start",
        "key_end",
    ],
    outputs: &["part"],
};

const PART_FOLD_BODY: &str = "\
const uint gi = threadgroup_position_in_grid.x;\n\
const uint lane = thread_index_in_simdgroup;\n\
const uint sg = simdgroup_index_in_threadgroup;\n\
const size_t qr = size_t(gi);\n\
if constexpr (HD == 128) {\n\
  const uint d0 = lane * 4u;\n\
  float M = -INFINITY;\n\
  float L = 0.0f;\n\
  float O[4] = {0.0f, 0.0f, 0.0f, 0.0f};\n\
  for (uint y = sg; y < uint(nch_a); y += uint(NSG)) {\n\
    const size_t pb = (qr * uint(nch_a) + y) * 130u;\n\
    const float2 p_ml = *(const device float2*)(part_a + pb);\n\
    const float2 oc_lo = *(const device float2*)(part_a + pb + 2u + d0);\n\
    const float2 oc_hi = *(const device float2*)(part_a + pb + 4u + d0);\n\
    float oc[4] = {oc_lo.x, oc_lo.y, oc_hi.x, oc_hi.y};\n\
    ik_attn_fold<4>(M, L, O, p_ml.x, p_ml.y, oc);\n\
  }\n\
  const uint y0_b = (uint(NSG) > 1u) ? ((sg + uint(NSG) - (uint(nch_a) % uint(NSG))) % uint(NSG)) : 0u;\n\
  for (uint y = y0_b; y < uint(nch_b); y += uint(NSG)) {\n\
    const size_t pb = (qr * uint(nch_b) + y) * 130u;\n\
    const float2 p_ml = *(const device float2*)(part_b + pb);\n\
    const float2 oc_lo = *(const device float2*)(part_b + pb + 2u + d0);\n\
    const float2 oc_hi = *(const device float2*)(part_b + pb + 4u + d0);\n\
    float oc[4] = {oc_lo.x, oc_lo.y, oc_hi.x, oc_hi.y};\n\
    ik_attn_fold<4>(M, L, O, p_ml.x, p_ml.y, oc);\n\
  }\n\
  if constexpr (NSG > 1) {\n\
    threadgroup float tg_m[NSG];\n\
    threadgroup float tg_l[NSG];\n\
    threadgroup float4 tg_o[NSG * 32u];\n\
    if (lane == 0u) { tg_m[sg] = M; tg_l[sg] = L; }\n\
    tg_o[sg * 32u + lane] = float4(O[0], O[1], O[2], O[3]);\n\
    threadgroup_barrier(mem_flags::mem_threadgroup);\n\
    if (sg > 0u) return;\n\
    for (uint s = 1u; s < uint(NSG); ++s) {\n\
      const float4 os = tg_o[s * 32u + lane];\n\
      float oc[4] = {os.x, os.y, os.z, os.w};\n\
      ik_attn_fold<4>(M, L, O, tg_m[s], tg_l[s], oc);\n\
    }\n\
  }\n\
  const size_t po = qr * 130u;\n\
  if (lane == 0u) { part_out[po] = M; part_out[po + 1u] = L; }\n\
  part_out[po + 2u + d0 + 0u] = O[0];\n\
  part_out[po + 2u + d0 + 1u] = O[1];\n\
  part_out[po + 2u + d0 + 2u] = O[2];\n\
  part_out[po + 2u + d0 + 3u] = O[3];\n\
  return;\n\
}\n\
constexpr uint ND = (uint(HD) + 31u) / 32u;\n\
float M = -INFINITY;\n\
float L = 0.0f;\n\
float O[ND];\n\
for (uint i = 0; i < ND; ++i) O[i] = 0.0f;\n\
for (uint y = 0u; y < uint(nch_a); ++y) {\n\
  const size_t pb = (qr * uint(nch_a) + y) * (uint(HD) + 2u);\n\
  float oc[ND];\n\
  for (uint i = 0; i < ND; ++i) {\n\
    const uint d = lane + 32u * i;\n\
    oc[i] = d < uint(HD) ? part_a[pb + 2u + d] : 0.0f;\n\
  }\n\
  ik_attn_fold<ND>(M, L, O, part_a[pb], part_a[pb + 1u], oc);\n\
}\n\
for (uint y = 0u; y < uint(nch_b); ++y) {\n\
  const size_t pb = (qr * uint(nch_b) + y) * (uint(HD) + 2u);\n\
  float oc[ND];\n\
  for (uint i = 0; i < ND; ++i) {\n\
    const uint d = lane + 32u * i;\n\
    oc[i] = d < uint(HD) ? part_b[pb + 2u + d] : 0.0f;\n\
  }\n\
  ik_attn_fold<ND>(M, L, O, part_b[pb], part_b[pb + 1u], oc);\n\
}\n\
const size_t po = qr * (uint(HD) + 2u);\n\
if (lane == 0u) { part_out[po] = M; part_out[po + 1u] = L; }\n\
for (uint i = 0; i < ND; ++i) {\n\
  const uint d = lane + 32u * i;\n\
  if (d < uint(HD)) part_out[po + 2u + d] = O[i];\n\
}\n";

const PART_FOLD: K = K {
    name: "ik_attn_part_fold",
    header: COMMON,
    body: PART_FOLD_BODY,
    inputs: &["part_a", "part_b", "nch_a", "nch_b"],
    outputs: &["part_out"],
};

const PART_RANGE_BODY: &str = "\
const uint g = threadgroup_position_in_grid.x;\n\
const uint y = threadgroup_position_in_grid.y;\n\
const uint lane = thread_index_in_simdgroup;\n\
const uint sg = simdgroup_index_in_threadgroup;\n\
const uint tid = thread_position_in_threadgroup.x;\n\
const uint nt = threads_per_threadgroup.x;\n\
constexpr uint ND = (uint(HD) + 31u) / 32u;\n\
const uint HKV = uint(hkv);\n\
const uint G = uint(hq) / HKV;\n\
const uint tile = g / HKV;\n\
const uint kvh = g % HKV;\n\
const uint r0 = tile * uint(rt);\n\
const uint r1 = min(r0 + uint(rt), uint(rows)) - 1u;\n\
const uint row = r0 + sg / G;\n\
const bool live = row < uint(rows);\n\
const uint h = kvh * G + sg % G;\n\
#ifdef IK_SHARED_PREFIX\n\
uint p_min_v = 0xffffffffu;\n\
uint p_max_v = 0u;\n\
for (uint rr = r0; rr <= r1; ++rr) {\n\
  const uint pr = uint(row_pos[rr]);\n\
  p_min_v = min(p_min_v, pr);\n\
  p_max_v = max(p_max_v, pr);\n\
}\n\
const uint p = uint(row_pos[live ? row : r0]);\n\
const uint lo = max(ik_attn_lo(p, uint(window)), uint(key_start));\n\
const uint p_min = p_min_v;\n\
const uint p_max = p_max_v;\n\
#elif defined(IK_TREE)\n\
const uint p = uint(pos0) + (live ? uint(depths[row]) : 0u);\n\
const uint lo = max(ik_attn_lo(p, uint(window)), uint(key_start));\n\
const uint p_min = uint(pos0);\n\
const uint p_max = uint(pos0) + uint(max_depth);\n\
#else\n\
const uint p = uint(pos0) + (live ? row : r0);\n\
const uint lo = max(ik_attn_lo(p, uint(window)), uint(key_start));\n\
const uint p_min = uint(pos0) + r0;\n\
const uint p_max = uint(pos0) + r1;\n\
#endif\n\
const uint lo_min = max(ik_attn_lo(p_min, uint(window)), uint(key_start));\n\
const uint c = uint(c0) + y;\n\
const uint ca = c * uint(CHUNK);\n\
const uint cb = ca + uint(CHUNK) - 1u;\n\
const uint ta = max(lo_min, ca);\n\
#ifdef IK_SHARED_PREFIX\n\
const uint tb = min(uint(key_end) - 1u, cb);\n\
const uint a = max(lo, ca);\n\
const uint b = tb;\n\
#else\n\
const uint tb = min(p_max, cb);\n\
const uint a = max(lo, ca);\n\
const uint b = min(p, cb);\n\
#endif\n\
const bool row_in_chunk = live && (a <= b);\n\
const size_t qr = size_t(live ? row : r0) * uint(hq) + h;\n\
float m = -INFINITY;\n\
float l = 0.0f;\n\
float o[ND];\n\
for (uint i = 0; i < ND; ++i) o[i] = 0.0f;\n\
#ifdef IK_TREE\n\
#ifdef IK_Q8\n\
constexpr uint SB = 8u;\n\
threadgroup float k_tile[SB * HD];\n\
threadgroup float v_tile[SB * HD];\n\
if (ta <= tb) {\n\
  ik_attn_keys_q8_tree<HD, DR, SB, QG>(ta, tb, uint(pos0), cb, row_in_chunk, row, a, b, p, lane, tid, nt,\n\
                                       q + qr * uint(HD), r + qr * uint(DR), relp, uint(rel_len), ks, vs, ksc, vsc,\n\
                                       leaf_masks, path_nodes, path_max_depth, uint(n_paths), kvh, HKV, uint(cap),\n\
                                       uint(origin), scale, k_tile, v_tile, m, l, o);\n\
}\n\
#else\n\
constexpr uint SB = (sizeof(StoreT) <= 2u) ? 16u : 8u;\n\
threadgroup StoreT k_tile[SB * HD];\n\
threadgroup StoreT v_tile[SB * HD];\n\
if (ta <= tb) {\n\
  ik_attn_keys_tree<HD, DR, SB>(ta, tb, uint(pos0), cb, row_in_chunk, row, a, b, p, lane, tid, nt, q + qr * uint(HD),\n\
                                r + qr * uint(DR), relp, uint(rel_len), ks, vs, leaf_masks, path_nodes, path_max_depth,\n\
                                uint(n_paths), kvh, HKV, uint(cap), uint(origin), scale, k_tile, v_tile, m, l, o);\n\
}\n\
#endif\n\
#else\n\
#ifdef IK_Q8\n\
constexpr uint SB = 8u;\n\
threadgroup float k_tile[SB * HD];\n\
threadgroup float v_tile[SB * HD];\n\
threadgroup float rel_tile[16u * 25u];\n\
if (ta <= tb) {\n\
  ik_attn_keys_q8_tiled<HD, DR, SB, QG>(ta, tb, p_min, p_max, row_in_chunk, a, b, p, lane, tid, nt, q + qr * uint(HD),\n\
                                        r + qr * uint(DR), relp, uint(rel_len), ks, vs, ksc, vsc, kvh, HKV, uint(cap),\n\
                                        uint(origin), scale, k_tile, v_tile, rel_tile, m, l, o);\n\
}\n\
#else\n\
constexpr uint SB = (sizeof(StoreT) <= 2u) ? 16u : 8u;\n\
threadgroup StoreT k_tile[SB * HD];\n\
threadgroup StoreT v_tile[SB * HD];\n\
threadgroup float rel_tile[16u * 25u];\n\
if (ta <= tb) {\n\
  ik_attn_keys_tiled<HD, DR, SB>(ta, tb, p_min, p_max, row_in_chunk, a, b, p, lane, tid, nt, q + qr * uint(HD),\n\
                                 r + qr * uint(DR), relp, uint(rel_len), ks, vs, kvh, HKV, uint(cap), uint(origin),\n\
                                 scale, k_tile, v_tile, rel_tile, m, l, o);\n\
}\n\
#endif\n\
#endif\n\
if (live) {\n\
  const size_t pb = (qr * uint(nch) + y) * (uint(HD) + 2u);\n\
  if (lane == 0u) { part[pb] = m; part[pb + 1u] = l; }\n\
#ifndef IK_TREE\n\
  if constexpr (HD == 128) {\n\
    const uint d0 = lane * 4u;\n\
    for (uint i = 0; i < 4u; ++i) part[pb + 2u + d0 + i] = o[i];\n\
  } else\n\
#endif\n\
  {\n\
    for (uint i = 0; i < ND; ++i) {\n\
      const uint d = lane + 32u * i;\n\
      if (d < uint(HD)) part[pb + 2u + d] = o[i];\n\
    }\n\
  }\n\
}\n";

const COMMON_SHARED: &str = concat!(
    "#define IK_SHARED_PREFIX 1\n",
    include_str!("../msl/attn_common.metal")
);
const COMMON_Q8_SHARED: &str = concat!(
    "#define IK_Q8 1\n#define IK_SHARED_PREFIX 1\n",
    include_str!("../msl/attn_common.metal")
);
const PART_RANGE: K = K {
    name: "ik_attn_part_range",
    header: COMMON,
    body: PART_RANGE_BODY,
    inputs: &[
        "q",
        "r",
        "relp",
        "ks",
        "vs",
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
        "key_start",
    ],
    outputs: &["part"],
};
const PART_Q8_RANGE: K = K {
    name: "ik_attn_part_q8_range",
    header: COMMON_Q8,
    body: PART_RANGE_BODY,
    inputs: &[
        "q",
        "r",
        "relp",
        "ks",
        "vs",
        "ksc",
        "vsc",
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
        "key_start",
    ],
    outputs: &["part"],
};
const PART_RANGE_TREE: K = K {
    name: "ik_attn_part_range_tree",
    header: COMMON_TREE,
    body: PART_RANGE_BODY,
    inputs: &[
        "q",
        "r",
        "relp",
        "ks",
        "vs",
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
        "key_start",
        "max_depth",
        "n_paths",
    ],
    outputs: &["part"],
};
const PART_Q8_RANGE_TREE: K = K {
    name: "ik_attn_part_q8_range_tree",
    header: COMMON_Q8_TREE,
    body: PART_RANGE_BODY,
    inputs: &[
        "q",
        "r",
        "relp",
        "ks",
        "vs",
        "ksc",
        "vsc",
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
        "key_start",
        "max_depth",
        "n_paths",
    ],
    outputs: &["part"],
};
const PART_SHARED_GENERIC: K = K {
    name: "ik_attn_part_shared_generic",
    header: COMMON_SHARED,
    body: PART_RANGE_BODY,
    inputs: &[
        "q",
        "r",
        "relp",
        "ks",
        "vs",
        "row_pos",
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
        "key_start",
        "key_end",
    ],
    outputs: &["part"],
};
const PART_Q8_SHARED_GENERIC: K = K {
    name: "ik_attn_part_q8_shared_generic",
    header: COMMON_Q8_SHARED,
    body: PART_RANGE_BODY,
    inputs: &[
        "q",
        "r",
        "relp",
        "ks",
        "vs",
        "ksc",
        "vsc",
        "row_pos",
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
        "key_start",
        "key_end",
    ],
    outputs: &["part"],
};

pub(crate) const fn decode_simd_rt_sg(rows: u32) -> u32 {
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
        .is_none_or(|sc| sc.group >= 4 && 128u32.is_multiple_of(sc.group));
    let align_ok = src.k.offset.is_multiple_of(16) && src.v.offset.is_multiple_of(16);
    let rt_sg = decode_simd_rt_sg(rows);
    let n_rt = rows.div_ceil(rt_sg);
    g.hd == 128 && g.dr <= 16 && q8_ok && align_ok && n_rt * grp <= 32
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DecodeAttnPath {
    Nax2,
    DecodeSimd,
    Fallback,
}

fn can_use_nax2_q8<B: Backend>(kit: &Kit<B>, g: &Geometry, src: &KvSrc<B>) -> bool {
    let Ok(grp) = g.group() else {
        return false;
    };
    let Some(sc) = &src.scales else {
        return false;
    };
    let align_ok = src.k.offset.is_multiple_of(16) && src.v.offset.is_multiple_of(16);
    kit.has_nax()
        && g.window == 0
        && g.hd == 128
        && g.dr <= 16
        && grp <= 16
        && sc.group == 128
        && align_ok
}

fn choose_decode_attn_path<B: Backend>(
    kit: &Kit<B>,
    g: &Geometry,
    src: &KvSrc<B>,
    rows: u32,
) -> Result<DecodeAttnPath> {
    if can_use_nax2_q8(kit, g, src) {
        return Ok(DecodeAttnPath::Nax2);
    }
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
    chunk: u32,
    c0: u32,
    nch: u32,
    key_start: u32,
    single: bool,
    out: &View<B>,
) -> Result<()> {
    let grp = g.group()?;
    let is_q8 = src.scales.is_some();
    let se = src.k.elem;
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
        Arg::scalar_u32(key_start),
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

#[allow(clippy::too_many_arguments)]
fn run_decode_simd_shared<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    shared_src: &KvSrc<B>,
    q: &View<B>,
    r: &View<B>,
    relp: &View<B>,
    row_pos: &View<B>,
    rows: u32,
    chunk: u32,
    key_end: u32,
    nch: u32,
    out: &View<B>,
) -> Result<()> {
    let grp = g.group()?;
    let is_q8 = shared_src.scales.is_some();
    let se = shared_src.k.elem;
    let rt_sg = decode_simd_rt_sg(rows);
    let rows_t = rows.min(16);
    let n_rt = rows_t.div_ceil(rt_sg);
    let rows_t_stride = n_rt * rt_sg;
    let ntiles = rows.div_ceil(rows_t_stride);
    let tg = n_rt * grp * 32;
    let mut tpl = vec![
        ("QT", ty(q.elem)),
        ("DR", int(g.dr)),
        ("CHUNK", int(chunk)),
        ("RT_SG", int(rt_sg)),
        ("ROWS_T", int(rows_t_stride)),
        ("SINGLE", TemplateValue::Bool(false)),
        ("HAS_G", TemplateValue::Bool(false)),
        ("OutT", ty(out.elem)),
    ];
    let mut args = vec![
        Arg::Buf(q),
        Arg::Buf(r),
        Arg::Buf(relp),
        Arg::Buf(&shared_src.k),
        Arg::Buf(&shared_src.v),
    ];
    if let Some(sc) = &shared_src.scales {
        tpl.push(("QG", int(sc.group)));
        args.extend([Arg::Buf(&sc.k), Arg::Buf(&sc.v)]);
    } else {
        tpl.push(("StoreT", ty(se)));
    }
    args.extend([Arg::Buf(q), Arg::Buf(q), Arg::Buf(row_pos)]);
    let kdef = if is_q8 {
        &DSIMD_PART_Q8_SHARED
    } else {
        &DSIMD_PART_SHARED
    };
    args.extend([
        Arg::scalar_u32(rows),
        Arg::scalar_u32(g.hq),
        Arg::scalar_u32(g.hkv),
        Arg::scalar_u32(shared_src.cap),
        Arg::scalar_u32(shared_src.origin),
        Arg::scalar_u32(g.window),
        Arg::scalar_u32(g.rel_len),
        Arg::scalar_f32(g.scale),
        Arg::scalar_u32(0),
        Arg::scalar_u32(nch),
        Arg::scalar_u32(0),
        Arg::scalar_u32(key_end),
    ]);
    kdef.run(
        kit,
        batch,
        &tpl,
        &args,
        &[out],
        [
            count(
                "attention dsimd part shared",
                u64::from(g.hkv) * u64::from(tg),
            )?,
            nch,
            ntiles,
        ],
        [tg, 1, 1],
    )
}

#[allow(clippy::too_many_arguments)]
fn run_part_range<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    src: &KvSrc<B>,
    q: &View<B>,
    r: &View<B>,
    relp: &View<B>,
    pos0_or_row_pos: EitherPos0<'_, B>,
    rows: u32,
    tree: Option<&crate::tree::TreeRun<'_, B>>,
    chunk: u32,
    c0: u32,
    nch: u32,
    key_start: u32,
    key_end: Option<u32>,
    out: &View<B>,
) -> Result<()> {
    let grp = g.group()?;
    let se = src.k.elem;
    let rt = rows.min((1024 / (grp * 32)).max(1)).min(4);
    let ntiles = rows.div_ceil(rt);
    let tg = rt * grp * 32;
    let mut tpl = vec![("HD", int(g.hd)), ("DR", int(g.dr)), ("CHUNK", int(chunk))];
    let mut args = vec![
        Arg::Buf(q),
        Arg::Buf(r),
        Arg::Buf(relp),
        Arg::Buf(&src.k),
        Arg::Buf(&src.v),
    ];
    let is_shared = matches!(pos0_or_row_pos, EitherPos0::RowPos(_));
    let kdef = match (&src.scales, is_shared, tree.is_some()) {
        (None, true, false) => {
            tpl.push(("StoreT", ty(se)));
            &PART_SHARED_GENERIC
        }
        (Some(sc), true, false) => {
            args.extend([Arg::Buf(&sc.k), Arg::Buf(&sc.v)]);
            tpl.push(("QG", int(sc.group)));
            &PART_Q8_SHARED_GENERIC
        }
        (None, false, false) => {
            tpl.push(("StoreT", ty(se)));
            &PART_RANGE
        }
        (Some(sc), false, false) => {
            args.extend([Arg::Buf(&sc.k), Arg::Buf(&sc.v)]);
            tpl.push(("QG", int(sc.group)));
            &PART_Q8_RANGE
        }
        (None, false, true) => {
            tpl.push(("StoreT", ty(se)));
            &PART_RANGE_TREE
        }
        (Some(sc), false, true) => {
            args.extend([Arg::Buf(&sc.k), Arg::Buf(&sc.v)]);
            tpl.push(("QG", int(sc.group)));
            &PART_Q8_RANGE_TREE
        }
        (_, true, true) => unreachable!("shared Phase A has no tree"),
    };
    if let Some(tr) = tree {
        args.extend([
            Arg::Buf(tr.depths),
            Arg::Buf(tr.leaf_masks),
            Arg::Buf(tr.path_nodes),
            Arg::Buf(tr.path_max_depth),
        ]);
    }
    match pos0_or_row_pos {
        EitherPos0::Pos0(p0) => args.push(Arg::scalar_u32(p0)),
        EitherPos0::RowPos(rp) => args.push(Arg::Buf(rp)),
    }
    args.extend([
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
        Arg::scalar_u32(key_start),
    ]);
    if let Some(ke) = key_end {
        args.push(Arg::scalar_u32(ke));
    }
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
                "attention part range",
                u64::from(ntiles) * u64::from(g.hkv) * u64::from(tg),
            )?,
            nch,
            1,
        ],
        [tg, 1, 1],
    )
}

enum EitherPos0<'a, B: Backend> {
    Pos0(u32),
    RowPos(&'a View<B>),
}

#[allow(clippy::too_many_arguments)]
fn run_part_fold<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    part_a: &View<B>,
    nch_a: u32,
    part_b: &View<B>,
    nch_b: u32,
    rows: u32,
    part_out: &View<B>,
) -> Result<()> {
    let nsg = if g.hd == 128 && nch_a + nch_b >= 64 {
        8u32
    } else {
        1u32
    };
    let tg = nsg * 32;
    PART_FOLD.run(
        kit,
        batch,
        &[("HD", int(g.hd)), ("NSG", int(nsg))],
        &[
            Arg::Buf(part_a),
            Arg::Buf(part_b),
            Arg::scalar_u32(nch_a),
            Arg::scalar_u32(nch_b),
        ],
        &[part_out],
        [
            count(
                "attention part fold",
                u64::from(rows) * u64::from(g.hq) * u64::from(tg),
            )?,
            1,
            1,
        ],
        [tg, 1, 1],
    )
}

/// Max keys packed into one `k_pack`/`v_pack` slab during NAX v2 prefill (multiple of 128 -> exact
/// TN alignment; keeps F32-KV packed slab L2/SLC-resident at ~33.5 MiB for 8 KV heads).
const NAX2_SLAB_KEYS: u32 = 4_096;

pub(crate) const fn nax2_q8_coop_tile(m_tot: u32) -> (u32, u32) {
    if m_tot <= 8 {
        (8, 4)
    } else if m_tot <= 16 {
        (16, 4)
    } else if m_tot <= 24 {
        (24, 8)
    } else if m_tot <= 48 {
        (48, 8)
    } else {
        (64, 8)
    }
}

#[allow(clippy::too_many_arguments)]
fn pack_nax2_q8_q<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    q: &View<B>,
    rows: u32,
    m_pad: u32,
    q_split: bool,
) -> Result<View<B>> {
    let planes: u64 = if q_split { 2 } else { 1 };
    let q_pack = kit.scratch(
        batch,
        Elem::F16,
        planes * u64::from(g.hkv) * u64::from(m_pad) * 128,
    )?;
    let n4 = count("nax2 q8 qpack", u64::from(g.hkv) * u64::from(m_pad) * 32)?;
    NAX2_Q8_QPACK.run(
        kit,
        batch,
        &[
            ("QT", ty(q.elem)),
            ("Q_SPLIT", TemplateValue::Bool(q_split)),
        ],
        &[
            Arg::Buf(q),
            Arg::scalar_u32(rows),
            Arg::scalar_u32(m_pad),
            Arg::scalar_u32(g.hq),
            Arg::scalar_u32(g.hkv),
            Arg::scalar_f32(g.scale),
        ],
        &[&q_pack],
        [n4, 1, 1],
        [256, 1, 1],
    )?;
    Ok(q_pack)
}

/// Launches NAX v2 decode/tree chunk partial kernel (`NAX2_PART*`) for all KV store types
/// (`F32`, `BF16`, `F16`, and `Q8`). For `Q8` with `QG == 128`, uses the cooperative native-`int8_t`
/// factored FP32-scale path (`NAX2_PART_Q8_COOP*`, `M = G * rows`) for high M5 Max occupancy and
/// strict 0-ULP parity across `1..=16` rows, trees, and 2-region shared-prefix decode.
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
    chunk: u32,
    c0: u32,
    nch: u32,
    key_start: u32,
    single: bool,
    out: &View<B>,
) -> Result<()> {
    let grp = g.group()?;
    let is_q8 = src.scales.is_some();
    let se = src.k.elem;
    let align_ok = src.k.offset.is_multiple_of(16) && src.v.offset.is_multiple_of(16);
    if let Some(sc) = &src.scales
        && sc.group == 128
        && align_ok
    {
        let m_tot = rows * grp;
        let (tm, nsg) = nax2_q8_coop_tile(m_tot);
        let m_pad = m_tot.div_ceil(tm) * tm;
        let ntiles = m_pad / tm;
        let tg = nsg * 32;
        let q_split = inp.q.elem != Elem::F16;
        let q_pack = pack_nax2_q8_q(kit, batch, g, inp.q, rows, m_pad, q_split)?;
        let tpl = [
            ("TM", int(tm)),
            ("NSG", int(nsg)),
            ("Q_SPLIT", TemplateValue::Bool(q_split)),
            ("CHUNK", int(chunk)),
            ("DR", int(g.dr)),
            ("RT", ty(inp.r.elem)),
            ("SINGLE", TemplateValue::Bool(single)),
            ("HAS_G", TemplateValue::Bool(inp.gate.is_some())),
            ("OutT", ty(out.elem)),
        ];
        let mut args = vec![
            Arg::Buf(&q_pack),
            Arg::Buf(inp.r),
            Arg::Buf(inp.relp),
            Arg::Buf(&src.k),
            Arg::Buf(&src.v),
            Arg::Buf(&sc.k),
            Arg::Buf(&sc.v),
            Arg::Buf(inp.sink),
            Arg::Buf(inp.gate.unwrap_or(inp.q)),
        ];
        let kdef = match tree {
            None => &NAX2_PART_Q8_COOP,
            Some(tr) => {
                args.extend([
                    Arg::Buf(tr.depths),
                    Arg::Buf(tr.leaf_masks),
                    Arg::Buf(tr.path_nodes),
                    Arg::Buf(tr.path_max_depth),
                ]);
                &NAX2_PART_Q8_COOP_TREE
            }
        };
        args.extend([
            Arg::scalar_u32(pos0),
            Arg::scalar_u32(rows),
            Arg::scalar_u32(m_pad),
            Arg::scalar_u32(g.hq),
            Arg::scalar_u32(g.hkv),
            Arg::scalar_u32(src.cap),
            Arg::scalar_u32(src.origin),
            Arg::scalar_u32(g.window),
            Arg::scalar_u32(g.rel_len),
            Arg::scalar_f32(g.scale),
            Arg::scalar_u32(c0),
            Arg::scalar_u32(nch),
            Arg::scalar_u32(key_start),
        ]);
        if let Some(tr) = tree {
            args.extend([Arg::scalar_u32(tr.max_depth), Arg::scalar_u32(tr.n_paths)]);
        }
        return kdef.run(
            kit,
            batch,
            &tpl,
            &args,
            &[out],
            [
                count(
                    "attention nax2 q8 coop",
                    u64::from(ntiles) * u64::from(g.hkv) * u64::from(tg),
                )?,
                if single { 1 } else { nch },
                1,
            ],
            [tg, 1, 1],
        );
    }
    let split_kv = (se == Elem::F32)
        || src
            .scales
            .as_ref()
            .is_some_and(|sc| sc.group != 128 || !align_ok);
    let kvt_p = if split_kv || is_q8 || se == Elem::F16 {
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
        Arg::scalar_u32(key_start),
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

/// Launches NAX v2 Phase-A shared-prefix partial kernel (`NAX2_PART_Q8_SHARED`) for `1..=64`
/// packed query rows against `[0..key_end)` of a Q8 shared prefix, matching [`run_nax2_part`] at
/// strict 0-ULP on chunk-aligned prefix boundaries.
#[allow(clippy::too_many_arguments)]
fn run_nax2_part_shared<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    shared_src: &KvSrc<B>,
    q: &View<B>,
    r: &View<B>,
    relp: &View<B>,
    row_pos: &View<B>,
    rows: u32,
    chunk: u32,
    key_end: u32,
    nch: u32,
    out: &View<B>,
) -> Result<()> {
    let grp = g.group()?;
    let sc = shared_src
        .scales
        .as_ref()
        .expect("run_nax2_part_shared requires Q8 scales");
    let align_ok = shared_src.k.offset.is_multiple_of(16) && shared_src.v.offset.is_multiple_of(16);
    if sc.group == 128 && align_ok {
        let m_tot = rows * grp;
        let (tm, nsg) = nax2_q8_coop_tile(m_tot);
        let m_pad = m_tot.div_ceil(tm) * tm;
        let ntiles = m_pad / tm;
        let tg = nsg * 32;
        let q_split = q.elem != Elem::F16;
        let q_pack = pack_nax2_q8_q(kit, batch, g, q, rows, m_pad, q_split)?;
        let tpl = [
            ("TM", int(tm)),
            ("NSG", int(nsg)),
            ("Q_SPLIT", TemplateValue::Bool(q_split)),
            ("CHUNK", int(chunk)),
            ("DR", int(g.dr)),
            ("RT", ty(r.elem)),
            ("SINGLE", TemplateValue::Bool(false)),
            ("HAS_G", TemplateValue::Bool(false)),
            ("OutT", ty(out.elem)),
        ];
        let args = [
            Arg::Buf(&q_pack),
            Arg::Buf(r),
            Arg::Buf(relp),
            Arg::Buf(&shared_src.k),
            Arg::Buf(&shared_src.v),
            Arg::Buf(&sc.k),
            Arg::Buf(&sc.v),
            Arg::Buf(q),
            Arg::Buf(q),
            Arg::Buf(row_pos),
            Arg::scalar_u32(rows),
            Arg::scalar_u32(m_pad),
            Arg::scalar_u32(g.hq),
            Arg::scalar_u32(g.hkv),
            Arg::scalar_u32(shared_src.cap),
            Arg::scalar_u32(shared_src.origin),
            Arg::scalar_u32(g.window),
            Arg::scalar_u32(g.rel_len),
            Arg::scalar_f32(g.scale),
            Arg::scalar_u32(0),
            Arg::scalar_u32(nch),
            Arg::scalar_u32(0),
            Arg::scalar_u32(key_end),
        ];
        return NAX2_PART_Q8_COOP_SHARED.run(
            kit,
            batch,
            &tpl,
            &args,
            &[out],
            [
                count(
                    "attention nax2 q8 coop shared",
                    u64::from(ntiles) * u64::from(g.hkv) * u64::from(tg),
                )?,
                nch,
                1,
            ],
            [tg, 1, 1],
        );
    }
    let split_kv = sc.group != 128 || !align_ok;
    let g_tg = grp.min(3);
    let g_tiles = grp.div_ceil(g_tg);
    let rows_t: u32 = if rows <= 8 { 8 } else { 16 };
    let single_row = rows == 1;
    let ntiles = rows.div_ceil(rows_t);
    let tg = g_tg * 32;
    let tpl = [
        ("SPLIT_KV", TemplateValue::Bool(split_kv)),
        ("KVT_P", ty(Elem::F16)),
        ("QG", int(sc.group)),
        ("QT", ty(q.elem)),
        ("RT", ty(r.elem)),
        ("CHUNK", int(chunk)),
        ("DR", int(g.dr)),
        ("G_TG", int(g_tg)),
        ("ROWS_T", int(rows_t)),
        ("SINGLE_ROW", TemplateValue::Bool(single_row)),
        ("SINGLE", TemplateValue::Bool(false)),
        ("HAS_G", TemplateValue::Bool(false)),
        ("OutT", ty(out.elem)),
    ];
    let args = [
        Arg::Buf(q),
        Arg::Buf(r),
        Arg::Buf(relp),
        Arg::Buf(&shared_src.k),
        Arg::Buf(&shared_src.v),
        Arg::Buf(&sc.k),
        Arg::Buf(&sc.v),
        Arg::Buf(q),
        Arg::Buf(q),
        Arg::Buf(row_pos),
        Arg::scalar_u32(rows),
        Arg::scalar_u32(g.hq),
        Arg::scalar_u32(g.hkv),
        Arg::scalar_u32(shared_src.cap),
        Arg::scalar_u32(shared_src.origin),
        Arg::scalar_u32(g.window),
        Arg::scalar_u32(g.rel_len),
        Arg::scalar_f32(g.scale),
        Arg::scalar_u32(0),
        Arg::scalar_u32(nch),
        Arg::scalar_u32(0),
        Arg::scalar_u32(key_end),
    ];
    NAX2_PART_Q8_SHARED.run(
        kit,
        batch,
        &tpl,
        &args,
        &[out],
        [
            count(
                "attention nax2 part shared",
                u64::from(ntiles) * u64::from(g.hkv) * u64::from(g_tiles) * u64::from(tg),
            )?,
            nch,
            1,
        ],
        [tg, 1, 1],
    )
}

fn q8_prefill_tn() -> u32 {
    static TN: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *TN.get_or_init(|| {
        match std::env::var("IK_PREFILL_Q8_TN")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
        {
            Some(128) => 128,
            _ => 64,
        }
    })
}

/// Launches slab-fused NAX v2 cooperative 4-SG FlashAttention prefill (`TM=32, NSG=4`,
/// `TN=64` default / `128` for Q8 `int8_t`, `TN=128` otherwise) over KV stores (`F32`, `BF16`,
/// `F16`, or `Q8`). Packs Q + transposed `relp_t` once, then processes KV in absolute-aligned
/// slabs of [`NAX2_SLAB_KEYS`] keys so `o_ch` stays in registers across the entire slab
/// (eliminating per-256-key DRAM `out` R+W thrash while keeping strict 0-ULP chunk-split
/// invariance).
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
    run_nax2_prefill_inner(kit, batch, g, None, src, inp, pos0, rows, se, oe, out)
}

#[allow(clippy::too_many_arguments)]
fn run_nax2_prefill_inner<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    shared: Option<(u32, &KvSrc<B>)>,
    priv_src: &KvSrc<B>,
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
    let nsg = NSG;
    let slab_keys = NAX2_SLAB_KEYS;
    let is_q8 = priv_src.scales.is_some();
    let q8_int8 = priv_src.scales.as_ref().is_some_and(|sc| sc.group == 128)
        && shared.is_none_or(|(_, sh)| sh.scales.as_ref().is_some_and(|sc| sc.group == 128));
    let tn = if q8_int8 { q8_prefill_tn() } else { TN };
    let q_split = inp.q.elem != Elem::F16;
    let fold_scale = !q8_int8;
    let split_kv = !q8_int8 && se == Elem::F32;
    let kvt_p = if split_kv || is_q8 || se == Elem::F16 {
        Elem::F16
    } else {
        Elem::BF16
    };
    let kv_planes: u64 = if split_kv { 2 } else { 1 };
    let rows_pad = rows.div_ceil(tm) * tm;

    // 1. Pack Q [rows][hq][128] (* scale when `fold_scale`) -> [1 or 2][hq][rows_pad][128] F16
    //    and transpose `relp` -> [rel_len][16] PT.
    let q_planes: u64 = if q_split { 2 } else { 1 };
    let q_pack = kit.scratch(
        batch,
        Elem::F16,
        q_planes * u64::from(g.hq) * u64::from(rows_pad) * 128,
    )?;
    let relp_t = kit.scratch(batch, inp.relp.elem, u64::from(g.rel_len) * 16)?;
    let qpack_n = (u64::from(rows_pad) * u64::from(g.hq) * 32).max(u64::from(g.rel_len) * 4);
    NAX2_QPACK.run(
        kit,
        batch,
        &[
            ("QT", ty(inp.q.elem)),
            ("PT", ty(inp.relp.elem)),
            ("Q_SPLIT", TemplateValue::Bool(q_split)),
            ("FOLD_SCALE", TemplateValue::Bool(fold_scale)),
        ],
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
    let crosses_shared = shared.is_some_and(|(p, _)| lo_min < p && p_max >= p);
    let multi_slab = s_last > s_first || crosses_shared;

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
    let mut run_sub_slab =
        |src: &KvSrc<B>, ta: u32, tb: u32, slab_first: bool, slab_last: bool| -> Result<()> {
            let k0 = (ta / tn) * tn;
            let n_pad = (tb - k0 + 1).div_ceil(tn) * tn;
            if q8_int8 {
                let sc = src.scales.as_ref().expect("q8_int8 requires Q8 scales");
                let kv_len = u64::from(g.hkv) * u64::from(n_pad) * 128;
                let sc_len = u64::from(g.hkv) * u64::from(n_pad);
                let k_pack = kit.scratch(batch, Elem::U8, kv_len)?;
                let v_pack = kit.scratch(batch, Elem::U8, kv_len)?;
                let ksc_pack = kit.scratch(batch, Elem::F32, sc_len)?;
                let vsc_pack = kit.scratch(batch, Elem::F32, sc_len)?;
                NAX2_KVPACK_Q8_RAW.run(
                    kit,
                    batch,
                    &[("FOLD_SCALE", TemplateValue::Bool(fold_scale))],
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
                        Arg::scalar_f32(g.scale),
                    ],
                    &[&k_pack, &v_pack, &ksc_pack, &vsc_pack],
                    [
                        count(
                            "nax2 kvpack q8 raw",
                            u64::from(n_pad) * u64::from(g.hkv) * 32,
                        )?,
                        1,
                        1,
                    ],
                    [256, 1, 1],
                )?;
                let hints = PipelineHints {
                    threadgroup_multiple_of_simd: true,
                    required_threads_per_threadgroup: Some([tg, 1, 1]),
                    max_threads_per_threadgroup: Some(tg),
                    persistent: false,
                };
                return NAX2_PREFILL_Q8_INT8.run_with_hints(
                    kit,
                    batch,
                    &[
                        ("TM", int(tm)),
                        ("TN", int(tn)),
                        ("NSG", int(nsg)),
                        ("Q_SPLIT", TemplateValue::Bool(q_split)),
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
                        Arg::Buf(&ksc_pack),
                        Arg::Buf(&vsc_pack),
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
                        count("nax2 prefill q8 int8", u64::from(ntiles) * u64::from(tg))?,
                        g.hq,
                        1,
                    ],
                    [tg, 1, 1],
                    hints,
                );
            }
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
            let hints = PipelineHints {
                threadgroup_multiple_of_simd: true,
                required_threads_per_threadgroup: Some([tg, 1, 1]),
                max_threads_per_threadgroup: Some(tg),
                persistent: false,
            };
            NAX2_PREFILL.run_with_hints(
                kit,
                batch,
                &[
                    ("TM", int(tm)),
                    ("TN", int(tn)),
                    ("NSG", int(nsg)),
                    ("Q_SPLIT", TemplateValue::Bool(q_split)),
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
                hints,
            )
        };

    for s_idx in s_first..=s_last {
        let slab_first = s_idx == s_first;
        let slab_last = s_idx == s_last;
        let slab_lo = s_idx * slab_keys;
        let slab_hi = slab_lo + slab_keys - 1;
        let ta = lo_min.max(slab_lo);
        let tb = p_max.min(slab_hi);
        match shared {
            Some((p, sh_src)) if tb < p => {
                run_sub_slab(sh_src, ta, tb, slab_first, slab_last)?;
            }
            Some((p, sh_src)) if ta < p && tb >= p => {
                run_sub_slab(sh_src, ta, p - 1, slab_first, false)?;
                run_sub_slab(priv_src, p, tb, false, slab_last)?;
            }
            _ => {
                run_sub_slab(priv_src, ta, tb, slab_first, slab_last)?;
            }
        }
    }
    if let Some(wo) = &work_out_opt {
        kit.ops.cast(batch, wo, out)?;
    }
    Ok(())
}

/// Keys per chunk for full visits (`window == 0`) up to 32K context; sliding visits (`window > 0`,
/// <= 1024 keys) stay fixed at [`ATTN_CHUNK_SLIDING`] (`128`) so 1-row sliding decode fans out
/// across >= 64 threadgroups instead of 8. Longer full visits step adaptively via
/// [`adaptive_full_chunk`] (`512 / 1024 / 2048 / 4096`) to keep `nch ∈ [33, 64]` across 32K–262K.
pub const ATTN_CHUNK: u32 = 512;

/// Fixed keys per chunk for sliding-window visits (`window > 0`, `<= 1024` keys -> `nch <= 9`).
pub const ATTN_CHUNK_SLIDING: u32 = 128;

/// Pure context-tiered full-attention chunk schedule (ignoring env overrides).
///
/// Steps at `32K / 64K / 128K` visible keys so `nch ∈ [33, 64]` at transitions (saturating both
/// 40-core M5 Max and 80-core M5 Ultra) while keeping `<= 32_768` 100% bit-identical to legacy
/// [`ATTN_CHUNK`] (`512`).
pub const fn adaptive_full_chunk_tier(visible_keys: u32) -> u32 {
    if visible_keys <= 32_768 {
        512
    } else if visible_keys <= 65_536 {
        1024
    } else if visible_keys <= 131_072 {
        2048
    } else {
        4096
    }
}

fn parse_full_chunk_val(raw: Option<&str>) -> Option<u32> {
    match raw.and_then(|s| s.parse::<u32>().ok()) {
        Some(v @ (512 | 1024 | 2048 | 4096)) => Some(v),
        _ => None,
    }
}

fn resolve_full_chunk(
    visible_keys: u32,
    is_q8: bool,
    q8_override: Option<u32>,
    full_override: Option<u32>,
) -> u32 {
    if is_q8 && let Some(v) = q8_override {
        return v;
    }
    if let Some(v) = full_override {
        return v;
    }
    adaptive_full_chunk_tier(visible_keys)
}

fn env_full_chunk_overrides() -> (Option<u32>, Option<u32>) {
    static OVERRIDES: std::sync::OnceLock<(Option<u32>, Option<u32>)> = std::sync::OnceLock::new();
    *OVERRIDES.get_or_init(|| {
        let q8 = parse_full_chunk_val(std::env::var("IK_ATTN_CHUNK_Q8").ok().as_deref());
        let full = parse_full_chunk_val(std::env::var("IK_ATTN_CHUNK_FULL").ok().as_deref());
        (q8, full)
    })
}

/// Context-tiered chunk size for full visits (`window == 0`).
///
/// Honors explicit env overrides `IK_ATTN_CHUNK_Q8` (when `is_q8 == true`) and
/// `IK_ATTN_CHUNK_FULL` when set to `512 | 1024 | 2048 | 4096` (so golden-capture tests can pin
/// `512` across arbitrary context lengths). Otherwise steps by `visible_keys`:
/// `<= 32_768 -> 512`, `<= 65_536 -> 1024`, `<= 131_072 -> 2048`, `> 131_072 -> 4096`.
pub fn adaptive_full_chunk(visible_keys: u32, is_q8: bool) -> u32 {
    let (q8_override, full_override) = env_full_chunk_overrides();
    resolve_full_chunk(visible_keys, is_q8, q8_override, full_override)
}

/// Distinct full-attention chunk sizes reachable across `1..=ctx_size` for a given override pair.
fn resolve_full_chunks_for_ctx(
    ctx_size: u64,
    is_q8: bool,
    q8_override: Option<u32>,
    full_override: Option<u32>,
) -> Vec<u32> {
    if ctx_size == 0 {
        return Vec::new();
    }
    let mut chunks = Vec::with_capacity(4);
    for probe in [1u64, 32_769, 65_537, 131_073] {
        if probe <= ctx_size {
            let c = resolve_full_chunk(probe as u32, is_q8, q8_override, full_override);
            if !chunks.contains(&c) {
                chunks.push(c);
            }
        }
    }
    chunks
}

/// All full-attention (`window == 0`) chunk sizes that [`adaptive_full_chunk`] can select over
/// `1..=ctx_size` (honoring `IK_ATTN_CHUNK_Q8` / `IK_ATTN_CHUNK_FULL` overrides).
///
/// - `ctx_size <= 32_768` → `[512]`
/// - `ctx_size <= 65_536` → `[512, 1024]`
/// - `ctx_size <= 131_072` → `[512, 1024, 2048]`
/// - `ctx_size > 131_072` → `[512, 1024, 2048, 4096]`
pub fn adaptive_full_chunks_for_ctx(ctx_size: u64, is_q8: bool) -> Vec<u32> {
    let (q8_override, full_override) = env_full_chunk_overrides();
    resolve_full_chunks_for_ctx(ctx_size, is_q8, q8_override, full_override)
}

/// Pre-compiles every full-attention (`window == 0`) decode, tree, shared-prefix, and combine
/// Metal pipeline specialized on `CHUNK` (and deep `NSG = 8` combine/fold) across all adaptive
/// chunk tiers reachable within `1..=ctx_size`.
///
/// Runs exclusively on unrun batches (dropped without committing): zero GPU execution, zero KV
/// prefill, and zero persistent scratch expansion, eliminating first-crossing Metal PSO JIT stalls
/// at 32K / 64K / 128K / 256K context lengths.
#[allow(clippy::too_many_arguments)]
pub fn warm_full_chunk_pipelines<B: Backend>(
    kit: &Kit<B>,
    g: &Geometry,
    kv_elem: Elem,
    q8_group: Option<u32>,
    q_elem: Elem,
    ctx_size: u64,
    with_tree: bool,
    with_shared_prefix: bool,
) -> Result<()> {
    if g.window > 0 || ctx_size == 0 {
        return Ok(());
    }
    let grp = g.group()?;
    let is_q8 = kv_elem == Elem::U8 && q8_group.is_some();
    let chunks = adaptive_full_chunks_for_ctx(ctx_size, is_q8);
    if chunks.is_empty() {
        return Ok(());
    }

    let b = kit.backend();
    let alloc_view = |elem: Elem, len: u64| -> Result<View<B>> {
        let bytes = len.saturating_mul(elem.size() as u64).max(4);
        Ok(View::new(b.alloc(bytes, BufKind::Scratch)?, elem, len))
    };

    let kv_row = u64::from(g.hkv) * u64::from(g.hd);
    let q_row = u64::from(g.hq) * u64::from(g.hd);
    let r_row = u64::from(g.hq) * u64::from(g.dr);
    let max_batch_rows = if with_shared_prefix {
        u64::from(MAX_BATCH_DECODE_ROWS)
    } else if with_tree {
        u64::from(MAX_DECODE_ROWS)
    } else {
        1u64
    };

    let scales = match q8_group {
        Some(group) if kv_elem == Elem::U8 => {
            if group == 0 || !kv_row.is_multiple_of(u64::from(group)) {
                return Err(shape(format!("8-bit warmup: group {group} of {kv_row}")));
            }
            let sc_len = kv_row / u64::from(group);
            Some(Q8Scales {
                k: alloc_view(Elem::F32, sc_len)?,
                v: alloc_view(Elem::F32, sc_len)?,
                group,
            })
        }
        _ => None,
    };
    let src = KvSrc {
        k: alloc_view(kv_elem, kv_row)?,
        v: alloc_view(kv_elem, kv_row)?,
        cap: 1,
        origin: 0,
        scales,
    };

    let q_all = alloc_view(q_elem, max_batch_rows * q_row)?;
    let r_all = alloc_view(Elem::F32, max_batch_rows * r_row)?;
    let relp = alloc_view(Elem::F32, u64::from(g.dr) * u64::from(g.rel_len))?;
    let sink_all = alloc_view(Elem::F32, max_batch_rows * u64::from(g.hq))?;
    let gate_all = alloc_view(Elem::F32, max_batch_rows * q_row)?;
    let out_all = alloc_view(
        Elem::F32,
        max_batch_rows.min(u64::from(MAX_DECODE_ROWS)) * q_row,
    )?;
    let part_all = alloc_view(
        Elem::F32,
        max_batch_rows * u64::from(g.hq) * 2 * (u64::from(g.hd) + 2),
    )?;
    let row_pos_all = alloc_view(Elem::U32, max_batch_rows)?;

    let tr_depths = alloc_view(Elem::U32, u64::from(MAX_DECODE_ROWS))?;
    let tr_leaves = alloc_view(Elem::U32, u64::from(MAX_DECODE_ROWS))?;
    let tr_paths = alloc_view(
        Elem::U32,
        u64::from(MAX_DECODE_ROWS) * u64::from(MAX_DECODE_ROWS),
    )?;
    let tr_pmax = alloc_view(Elem::U32, u64::from(MAX_DECODE_ROWS))?;

    let row_limit = if with_tree { MAX_DECODE_ROWS } else { 1 };
    let path_for_rows =
        |rows: u32| -> Result<DecodeAttnPath> { choose_decode_attn_path(kit, g, &src, rows) };
    let decode_sig = |rows: u32, path: DecodeAttnPath| -> (u8, u32, u32) {
        match path {
            DecodeAttnPath::Nax2 => {
                if src.scales.as_ref().is_some_and(|sc| sc.group == 128) {
                    let (tm, nsg) = nax2_q8_coop_tile(rows * grp);
                    (0, tm, nsg)
                } else {
                    (1, if rows <= 8 { 8 } else { 16 }, u32::from(rows == 1))
                }
            }
            DecodeAttnPath::DecodeSimd => (2, decode_simd_rt_sg(rows), 0),
            DecodeAttnPath::Fallback => (3, 0, 0),
        }
    };

    let mut non_tree_reps: Vec<(u32, DecodeAttnPath)> = Vec::new();
    let mut seen_nt = std::collections::HashSet::new();
    for r in 1..=row_limit {
        let p = path_for_rows(r)?;
        if seen_nt.insert(decode_sig(r, p)) {
            non_tree_reps.push((r, p));
        }
    }

    let mut tree_reps: Vec<(u32, DecodeAttnPath)> = Vec::new();
    if with_tree {
        let mut seen_tr = std::collections::HashSet::new();
        for r in 2..=MAX_DECODE_ROWS {
            let p = path_for_rows(r)?;
            if seen_tr.insert(decode_sig(r, p)) {
                tree_reps.push((r, p));
            }
        }
    }

    let mut shared_reps: Vec<u32> = Vec::new();
    if with_shared_prefix {
        let use_nax2_sh = can_use_nax2_q8(kit, g, &src);
        let use_dsimd_sh = !use_nax2_sh && can_use_decode_simd(g, &src, 1);
        let mut seen_sh = std::collections::HashSet::new();
        for r in 1..=MAX_BATCH_DECODE_ROWS {
            let sig = if use_nax2_sh {
                let (tm, nsg) = nax2_q8_coop_tile(r * grp);
                (0u8, tm, nsg)
            } else if use_dsimd_sh {
                let rt_sg = decode_simd_rt_sg(r);
                let rows_t_stride = r.min(16).div_ceil(rt_sg) * rt_sg;
                (1u8, rt_sg, rows_t_stride)
            } else {
                (2u8, 0, 0)
            };
            if seen_sh.insert(sig) {
                shared_reps.push(r);
            }
        }
    }

    let encode_fallback = |batch: &mut B::Batch,
                           inp: &AttnIn<'_, B>,
                           rows: u32,
                           tree: Option<&crate::tree::TreeRun<'_, B>>,
                           chunk: u32,
                           single: bool,
                           out_v: &View<B>|
     -> Result<()> {
        let rt = rows.min((1024 / (grp * 32)).max(1)).min(4);
        let ntiles = rows.div_ceil(rt);
        let tg = rt * grp * 32;
        let mut tpl = vec![
            ("HD", int(g.hd)),
            ("DR", int(g.dr)),
            ("CHUNK", int(chunk)),
            ("SINGLE", TemplateValue::Bool(single)),
            ("HAS_G", TemplateValue::Bool(inp.gate.is_some())),
            ("OutT", ty(Elem::F32)),
        ];
        if tree.is_none() {
            tpl.push(("KT", int(32)));
        }
        let mut args = vec![
            Arg::Buf(inp.q),
            Arg::Buf(inp.r),
            Arg::Buf(inp.relp),
            Arg::Buf(&src.k),
            Arg::Buf(&src.v),
        ];
        let kdef = match (&src.scales, tree.is_some()) {
            (None, false) => {
                tpl.push(("StoreT", ty(src.k.elem)));
                &PART
            }
            (None, true) => {
                tpl.push(("StoreT", ty(src.k.elem)));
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
        let nch = if single { 1u32 } else { 2u32 };
        args.extend([
            Arg::scalar_u32(0),
            Arg::scalar_u32(rows),
            Arg::scalar_u32(g.hq),
            Arg::scalar_u32(g.hkv),
            Arg::scalar_u32(src.cap),
            Arg::scalar_u32(src.origin),
            Arg::scalar_u32(g.window),
            Arg::scalar_u32(g.rel_len),
            Arg::scalar_f32(g.scale),
            Arg::scalar_u32(0),
            Arg::scalar_u32(nch),
            Arg::scalar_u32(rt),
        ]);
        if let Some(tr) = tree {
            args.extend([Arg::scalar_u32(tr.max_depth), Arg::scalar_u32(tr.n_paths)]);
        }
        kdef.run(
            kit,
            batch,
            &tpl,
            &args,
            &[out_v],
            [
                count(
                    "attention warmup fallback",
                    u64::from(ntiles) * u64::from(g.hkv) * u64::from(tg),
                )?,
                nch,
                1,
            ],
            [tg, 1, 1],
        )
    };

    let single_chunk = chunk_for_context(0, 1, is_q8);
    for &chunk in &chunks {
        let can_single = chunk == single_chunk;
        let mut batch = b.begin();

        for &(rows, path) in &non_tree_reps {
            let ru = u64::from(rows);
            let q_s = q_all.slice(0, ru * q_row);
            let r_s = r_all.slice(0, ru * r_row);
            let sink_s = sink_all.slice(0, ru * u64::from(g.hq));
            let gate_s = gate_all.slice(0, ru * q_row);
            let out_s = out_all.slice(0, ru * q_row);
            let part_s = part_all.slice(0, ru * u64::from(g.hq) * 2 * (u64::from(g.hd) + 2));
            let inp = AttnIn {
                q: &q_s,
                r: &r_s,
                relp: &relp,
                sink: &sink_s,
                gate: Some(&gate_s),
            };
            let modes: &[bool] = if can_single { &[false, true] } else { &[false] };
            for &single in modes {
                let dst = if single { &out_s } else { &part_s };
                let nch = if single { 1 } else { 2 };
                match path {
                    DecodeAttnPath::Nax2 => run_nax2_part(
                        kit, &mut batch, g, &src, &inp, 0, rows, None, chunk, 0, nch, 0, single,
                        dst,
                    )?,
                    DecodeAttnPath::DecodeSimd => run_decode_simd(
                        kit, &mut batch, g, &src, &inp, 0, rows, None, chunk, 0, nch, 0, single,
                        dst,
                    )?,
                    DecodeAttnPath::Fallback => {
                        encode_fallback(&mut batch, &inp, rows, None, chunk, single, dst)?;
                    }
                }
            }
        }

        for &(rows, path) in &tree_reps {
            let ru = u64::from(rows);
            let q_s = q_all.slice(0, ru * q_row);
            let r_s = r_all.slice(0, ru * r_row);
            let sink_s = sink_all.slice(0, ru * u64::from(g.hq));
            let gate_s = gate_all.slice(0, ru * q_row);
            let out_s = out_all.slice(0, ru * q_row);
            let part_s = part_all.slice(0, ru * u64::from(g.hq) * 2 * (u64::from(g.hd) + 2));
            let inp = AttnIn {
                q: &q_s,
                r: &r_s,
                relp: &relp,
                sink: &sink_s,
                gate: Some(&gate_s),
            };
            let tree = crate::tree::TreeRun {
                depths: &tr_depths,
                conv_src: &tr_depths,
                leaf_masks: &tr_leaves,
                path_nodes: &tr_paths,
                path_max_depth: &tr_pmax,
                max_depth: rows.saturating_sub(1),
                n_paths: 1,
            };
            let modes: &[bool] = if can_single { &[false, true] } else { &[false] };
            for &single in modes {
                let dst = if single { &out_s } else { &part_s };
                let nch = if single { 1 } else { 2 };
                match path {
                    DecodeAttnPath::Nax2 => run_nax2_part(
                        kit,
                        &mut batch,
                        g,
                        &src,
                        &inp,
                        0,
                        rows,
                        Some(&tree),
                        chunk,
                        0,
                        nch,
                        0,
                        single,
                        dst,
                    )?,
                    DecodeAttnPath::DecodeSimd => run_decode_simd(
                        kit,
                        &mut batch,
                        g,
                        &src,
                        &inp,
                        0,
                        rows,
                        Some(&tree),
                        chunk,
                        0,
                        nch,
                        0,
                        single,
                        dst,
                    )?,
                    DecodeAttnPath::Fallback => {
                        encode_fallback(&mut batch, &inp, rows, Some(&tree), chunk, single, dst)?;
                    }
                }
            }
        }

        if with_shared_prefix {
            let use_nax2_sh = can_use_nax2_q8(kit, g, &src);
            let use_dsimd_sh = !use_nax2_sh && can_use_decode_simd(g, &src, 1);
            for &rows in &shared_reps {
                let ru = u64::from(rows);
                let q_s = q_all.slice(0, ru * q_row);
                let r_s = r_all.slice(0, ru * r_row);
                let rp_s = row_pos_all.slice(0, ru);
                let part_s = part_all.slice(0, ru * u64::from(g.hq) * 2 * (u64::from(g.hd) + 2));
                if use_nax2_sh {
                    run_nax2_part_shared(
                        kit, &mut batch, g, &src, &q_s, &r_s, &relp, &rp_s, rows, chunk, chunk, 2,
                        &part_s,
                    )?;
                } else if use_dsimd_sh {
                    run_decode_simd_shared(
                        kit, &mut batch, g, &src, &q_s, &r_s, &relp, &rp_s, rows, chunk, chunk, 2,
                        &part_s,
                    )?;
                } else {
                    run_part_range(
                        kit,
                        &mut batch,
                        g,
                        &src,
                        &q_s,
                        &r_s,
                        &relp,
                        EitherPos0::RowPos(&rp_s),
                        rows,
                        None,
                        chunk,
                        0,
                        2,
                        0,
                        Some(chunk),
                        &part_s,
                    )?;
                }
            }
        }

        drop(batch);
    }

    // Warm `COMBINE` (`NSG = 1` and, when `max_nch >= 64` is reachable, `NSG = 8`) plus
    // `PART_FOLD` (`NSG = 1` and `NSG = 8`) for shared-prefix 2-region combine.
    let min_chunk = chunks.iter().copied().min().unwrap_or(ATTN_CHUNK);
    let max_nch = (ctx_size as u32).saturating_sub(1) / min_chunk + 1;
    let mut batch = b.begin();
    let q_1 = q_all.slice(0, q_row);
    let r_1 = r_all.slice(0, r_row);
    let sink_1 = sink_all.slice(0, u64::from(g.hq));
    let gate_1 = gate_all.slice(0, q_row);
    let out_1 = out_all.slice(0, q_row);
    let part_1 = part_all.slice(0, u64::from(g.hq) * 2 * (u64::from(g.hd) + 2));
    let inp_1 = AttnIn {
        q: &q_1,
        r: &r_1,
        relp: &relp,
        sink: &sink_1,
        gate: Some(&gate_1),
    };
    run_combine(kit, &mut batch, g, &part_1, &inp_1, 1, 2, Elem::F32, &out_1)?;
    if max_nch >= 64 {
        run_combine(
            kit,
            &mut batch,
            g,
            &part_1,
            &inp_1,
            1,
            64,
            Elem::F32,
            &out_1,
        )?;
    }
    if with_shared_prefix {
        run_part_fold(kit, &mut batch, g, &part_1, 1, &part_1, 1, 1, &part_1)?;
        if max_nch >= 64 {
            run_part_fold(kit, &mut batch, g, &part_1, 63, &part_1, 1, 1, &part_1)?;
        }
    }
    drop(batch);

    Ok(())
}

/// Chunk size for `(window, visible_keys, is_q8)`: fixed `128` for sliding visits (`window > 0`),
/// [`adaptive_full_chunk`] for full visits (`window == 0`).
pub fn chunk_for_context(window: u32, visible_keys: u32, is_q8: bool) -> u32 {
    if window > 0 {
        ATTN_CHUNK_SLIDING
    } else {
        adaptive_full_chunk(visible_keys, is_q8)
    }
}

/// Chunk size for `(window, is_q8)` at baseline context (`<= 32_768` visible keys): `128` for
/// sliding visits (`window > 0`), and [`adaptive_full_chunk`] at `ATTN_CHUNK` for full visits.
/// Prefer [`chunk_for_context`] whenever the visible key count is known.
pub fn chunk_for_store(window: u32, is_q8: bool) -> u32 {
    chunk_for_context(window, ATTN_CHUNK, is_q8)
}

/// Chunk size for `window` at baseline context: `128` for sliding visits, [`ATTN_CHUNK`] for full
/// visits.
pub const fn chunk_for(window: u32) -> u32 {
    if window > 0 {
        ATTN_CHUNK_SLIDING
    } else {
        ATTN_CHUNK
    }
}

fn validate_explicit_chunk(window: u32, chunk: u32) -> Result<()> {
    let ok = if window > 0 {
        chunk == ATTN_CHUNK_SLIDING
    } else {
        matches!(chunk, 512 | 1024 | 2048 | 4096)
    };
    if !ok {
        return Err(shape(format!(
            "unsupported attention chunk {chunk} for window={window}"
        )));
    }
    Ok(())
}

pub(crate) fn decode_visible_keys(
    g: &Geometry,
    pos0: u32,
    rows: u32,
    max_depth: Option<u32>,
) -> (u32, u32) {
    let last = match max_depth {
        Some(md) => pos0.saturating_add(md),
        None => pos0.saturating_add(rows.saturating_sub(1)),
    };
    let visible = last.saturating_sub(g.lo(pos0)).saturating_add(1);
    (last, visible)
}

/// Selected chunk size for a decode/tree call at `(pos0, rows, max_depth, is_q8)`.
pub fn decode_chunk_for_store(
    g: &Geometry,
    pos0: u32,
    rows: u32,
    max_depth: Option<u32>,
    is_q8: bool,
) -> u32 {
    let (_, visible_keys) = decode_visible_keys(g, pos0, rows, max_depth);
    chunk_for_context(g.window, visible_keys, is_q8)
}

/// Most rows of a single slot's decode/verify tree step (16 for F4 tree verify, T21).
pub const MAX_DECODE_ROWS: u32 = 16;
/// Alias for [`MAX_DECODE_ROWS`]: per-slot `VerifyTree` and `attn_decode_simd` row limit.
pub const MAX_SLOT_VERIFY_ROWS: u32 = MAX_DECODE_ROWS;
/// Most total rows across all active slots in one batched decode/verify forward (`Σ r_s <= 64`).
pub const MAX_BATCH_DECODE_ROWS: u32 = 64;
/// Maximum `nch` for fused `ik_attn_combine_hfull` (keeps `part` L2-resident and avoids 1-TG serial
/// chunk folding at deep context; covers 100% of sliding visits at all context lengths since
/// window=1024 -> nch<=9, and full visits up to `32 * chunk`).
pub const MAX_COMBINE_HFULL_NCH: u32 = 32;

/// Number of attention chunks `nch` for a decode/tree call at `(pos0, rows, max_depth, is_q8)`.
pub fn decode_nch_for_store(
    g: &Geometry,
    pos0: u32,
    rows: u32,
    max_depth: Option<u32>,
    is_q8: bool,
) -> u32 {
    let (last, visible_keys) = decode_visible_keys(g, pos0, rows, max_depth);
    let chunk = chunk_for_context(g.window, visible_keys, is_q8);
    let c0 = g.lo(pos0) / chunk;
    last / chunk - c0 + 1
}

/// Number of attention chunks `nch` for a decode/tree call at `(pos0, rows, max_depth)`.
pub fn decode_nch(g: &Geometry, pos0: u32, rows: u32, max_depth: Option<u32>) -> u32 {
    decode_nch_for_store(g, pos0, rows, max_depth, false)
}

/// True when fused `decode_hfull` / `decode_tree_hfull` can replace `ik_attn_combine` +
/// `hrnax_hfull_only` for store type `is_q8`.
/// Covers `1..=MAX_COMBINE_HFULL_NCH` (`nch == 1` avoids intermediate `o` / `hrnax_hfull_only`;
/// `2..=32` folds chunks into rotated `(x_rot, c_out)` in one dispatch while keeping deep full
/// visits on parallel multi-TG `ik_attn_combine`).
pub fn can_combine_hfull_for_store(
    g: &Geometry,
    pos0: u32,
    rows: u32,
    max_depth: Option<u32>,
    is_q8: bool,
) -> bool {
    let nch = decode_nch_for_store(g, pos0, rows, max_depth, is_q8);
    let k_dim = g.hq * g.hd;
    (1..=MAX_COMBINE_HFULL_NCH).contains(&nch)
        && k_dim > 0
        && k_dim <= 4096
        && k_dim.is_multiple_of(128)
        && g.hd >= 4
        && g.hd.is_power_of_two()
}

/// True when fused `decode_hfull` / `decode_tree_hfull` can replace `ik_attn_combine` +
/// `hrnax_hfull_only` (non-Q8 store). Prefer [`can_combine_hfull_for_store`] when store type is
/// known.
pub fn can_combine_hfull(g: &Geometry, pos0: u32, rows: u32, max_depth: Option<u32>) -> bool {
    can_combine_hfull_for_store(g, pos0, rows, max_depth, false)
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

    pub(crate) fn group(&self) -> Result<u32> {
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
    let first = g.lo(pos0);
    let visible_keys = (last.saturating_sub(u64::from(first)) + 1).min(u64::from(u32::MAX)) as u32;
    let chunk = chunk_for_context(g.window, visible_keys, src.scales.is_some());
    if rows == 0 || last > u64::from(u32::MAX) - u64::from(chunk) {
        return Err(shape(format!("attention of {rows} rows at {pos0}")));
    }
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
    let is_q8 = src.scales.is_some();
    if !can_combine_hfull_for_store(g, pos0, rows, max_depth, is_q8) {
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
    let (last, visible_keys) = decode_visible_keys(g, pos0, rows, max_depth);
    let chunk = chunk_for_context(g.window, visible_keys, is_q8);
    let c0 = g.lo(pos0) / chunk;
    let nch = last / chunk - c0 + 1;
    let se = src.k.elem;
    let path = choose_decode_attn_path(kit, g, src, rows)?;

    let plen = u64::from(rows) * u64::from(g.hq) * u64::from(nch) * (u64::from(g.hd) + 2);
    let part = kit.scratch(batch, Elem::F32, plen)?;

    match path {
        DecodeAttnPath::DecodeSimd => {
            run_decode_simd(
                kit, batch, g, src, inp, pos0, rows, tree, chunk, c0, nch, 0, false, &part,
            )?;
        }
        DecodeAttnPath::Nax2 => {
            run_nax2_part(
                kit, batch, g, src, inp, pos0, rows, tree, chunk, c0, nch, 0, false, &part,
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
/// boundaries within a chunk tier (EI-D8, EI-D10, T21).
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
    let chunk = decode_chunk_for_store(g, pos0, rows, Some(tree.max_depth), src.scales.is_some());
    decode_tree_inner(kit, batch, g, src, inp, pos0, rows, tree, chunk, out)
}

/// [`decode_tree`] with an explicit chunk size (`128` for sliding visits; `512 | 1024 | 2048 | 4096`
/// for full visits).
#[allow(clippy::too_many_arguments)]
pub fn decode_tree_with_chunk<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    src: &KvSrc<B>,
    inp: &AttnIn<'_, B>,
    pos0: u32,
    rows: u32,
    tree: &crate::tree::TreeRun<'_, B>,
    chunk: u32,
    out: &View<B>,
) -> Result<()> {
    validate_explicit_chunk(g.window, chunk)?;
    decode_tree_inner(kit, batch, g, src, inp, pos0, rows, tree, chunk, out)
}

#[allow(clippy::too_many_arguments)]
fn decode_tree_inner<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    src: &KvSrc<B>,
    inp: &AttnIn<'_, B>,
    pos0: u32,
    rows: u32,
    tree: &crate::tree::TreeRun<'_, B>,
    chunk: u32,
    out: &View<B>,
) -> Result<()> {
    if !(1..=MAX_DECODE_ROWS).contains(&rows) {
        return Err(shape(format!("decode tree attention of {rows} rows")));
    }
    let (se, oe) = check(g, src, inp, pos0, rows, out)?;
    let grp = g.group()?;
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
                    chunk,
                    c0,
                    nch,
                    0,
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
                    chunk,
                    c0,
                    nch,
                    0,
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
                    chunk,
                    c0,
                    nch,
                    0,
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
                    chunk,
                    c0,
                    nch,
                    0,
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

/// [`decode`] with an explicit chunk size (`128` for sliding visits; `512 | 1024 | 2048 | 4096`
/// for full visits).
#[allow(clippy::too_many_arguments)]
pub fn decode_with_chunk<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    src: &KvSrc<B>,
    inp: &AttnIn<'_, B>,
    pos0: u32,
    rows: u32,
    chunk: u32,
    out: &View<B>,
) -> Result<()> {
    validate_explicit_chunk(g.window, chunk)?;
    decode_tiled_inner(kit, batch, g, src, inp, pos0, rows, 32, chunk, out)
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
    let chunk = decode_chunk_for_store(g, pos0, rows, None, src.scales.is_some());
    decode_tiled_inner(kit, batch, g, src, inp, pos0, rows, key_tile, chunk, out)
}

#[allow(clippy::too_many_arguments)]
fn decode_tiled_inner<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    src: &KvSrc<B>,
    inp: &AttnIn<'_, B>,
    pos0: u32,
    rows: u32,
    key_tile: u32,
    chunk: u32,
    out: &View<B>,
) -> Result<()> {
    if !(1..=MAX_DECODE_ROWS).contains(&rows) || ![8, 16, 32].contains(&key_tile) {
        return Err(shape(format!(
            "decode attention of {rows} rows, key tile {key_tile}"
        )));
    }
    let (se, oe) = check(g, src, inp, pos0, rows, out)?;
    let grp = g.group()?;
    let c0 = g.lo(pos0) / chunk;
    let nch = (pos0 + rows - 1) / chunk - c0 + 1;
    let single = nch == 1;
    let path = choose_decode_attn_path(kit, g, src, rows)?;
    if path != DecodeAttnPath::Fallback {
        if single {
            return match path {
                DecodeAttnPath::DecodeSimd => run_decode_simd(
                    kit, batch, g, src, inp, pos0, rows, None, chunk, c0, nch, 0, true, out,
                ),
                DecodeAttnPath::Nax2 => run_nax2_part(
                    kit, batch, g, src, inp, pos0, rows, None, chunk, c0, nch, 0, true, out,
                ),
                DecodeAttnPath::Fallback => unreachable!(),
            };
        }
        let plen = u64::from(rows) * u64::from(g.hq) * u64::from(nch) * (u64::from(g.hd) + 2);
        let part = kit.scratch(batch, Elem::F32, plen)?;
        match path {
            DecodeAttnPath::DecodeSimd => {
                run_decode_simd(
                    kit, batch, g, src, inp, pos0, rows, None, chunk, c0, nch, 0, false, &part,
                )?;
            }
            DecodeAttnPath::Nax2 => {
                run_nax2_part(
                    kit, batch, g, src, inp, pos0, rows, None, chunk, c0, nch, 0, false, &part,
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
    let visible_keys = (pos0 + rows - 1) - g.lo(pos0) + 1;
    let chunk = chunk_for_context(g.window, visible_keys, src.scales.is_some());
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

fn check_kv_src<B: Backend>(g: &Geometry, src: &KvSrc<B>, what: &'static str) -> Result<Elem> {
    let se = src.k.elem;
    let len = u64::from(src.cap) * u64::from(g.hkv) * u64::from(g.hd);
    match &src.scales {
        None if matches!(se, Elem::BF16 | Elem::F16 | Elem::F32) => {}
        Some(sc) if se == Elem::U8 => {
            if sc.group == 0 || !len.is_multiple_of(u64::from(sc.group)) {
                return Err(shape(format!(
                    "8-bit {what}: group {} of {len} values",
                    sc.group
                )));
            }
            exact("k scales", &sc.k, Elem::F32, len / u64::from(sc.group))?;
            exact("v scales", &sc.v, Elem::F32, len / u64::from(sc.group))?;
        }
        _ => {
            return Err(ops::OpsError::BadType { what, elem: se });
        }
    }
    exact("k", &src.k, se, len)?;
    exact("v", &src.v, se, len)?;
    Ok(se)
}

/// Number of chunk partials per `(row, head)` produced by [`decode_shared_prefix_part`] for
/// `shared_len` keys on a full-attention visit (`window == 0`) with a non-Q8 store. Prefer
/// [`decode_shared_prefix_nch_for_store`] when store type is known.
pub fn decode_shared_prefix_nch(shared_len: u32) -> u32 {
    decode_shared_prefix_nch_for_store(shared_len, false)
}

/// Number of chunk partials per `(row, head)` produced by [`decode_shared_prefix_part`] for
/// `shared_len` keys on a full-attention visit (`window == 0`) with store type `is_q8`.
pub fn decode_shared_prefix_nch_for_store(shared_len: u32, is_q8: bool) -> u32 {
    shared_len.div_ceil(adaptive_full_chunk(shared_len, is_q8))
}

/// Total number of chunk partials (Phase A shared `[0..shared_len)` + Phase B private
/// `[shared_len..last]`) for a 2-region full-attention decode/tree step with store type `is_q8`.
pub fn decode_2region_nch_for_store(
    g: &Geometry,
    shared_len: u32,
    pos0: u32,
    rows: u32,
    max_depth: Option<u32>,
    is_q8: bool,
) -> u32 {
    let chunk_a = chunk_for_context(g.window, shared_len, is_q8);
    let nch_a = shared_len.div_ceil(chunk_a);
    let last = match max_depth {
        Some(md) => pos0.saturating_add(md),
        None => pos0.saturating_add(rows.saturating_sub(1)),
    };
    let tail_visible = last.saturating_sub(shared_len).saturating_add(1);
    let chunk_b = chunk_for_context(g.window, tail_visible, is_q8);
    let c0_b = shared_len / chunk_b;
    let nch_b = (last / chunk_b).saturating_sub(c0_b) + 1;
    nch_a + nch_b
}

/// Total number of chunk partials (Phase A shared `[0..shared_len)` + Phase B private
/// `[shared_len..last]`) for a 2-region full-attention decode/tree step (non-Q8 store). Prefer
/// [`decode_2region_nch_for_store`] when store type is known.
pub fn decode_2region_nch(
    g: &Geometry,
    shared_len: u32,
    pos0: u32,
    rows: u32,
    max_depth: Option<u32>,
) -> u32 {
    decode_2region_nch_for_store(g, shared_len, pos0, rows, max_depth, false)
}

/// True when 2-region decode can fuse `ik_attn_combine_hfull` (`total_nch <= MAX_COMBINE_HFULL_NCH`)
/// for store type `is_q8`.
pub fn can_combine_2region_hfull_for_store(
    g: &Geometry,
    shared_len: u32,
    pos0: u32,
    rows: u32,
    max_depth: Option<u32>,
    is_q8: bool,
) -> bool {
    let nch = decode_2region_nch_for_store(g, shared_len, pos0, rows, max_depth, is_q8);
    let k_dim = g.hq * g.hd;
    (1..=MAX_COMBINE_HFULL_NCH).contains(&nch)
        && k_dim > 0
        && k_dim <= 4096
        && k_dim.is_multiple_of(128)
        && g.hd >= 4
        && g.hd.is_power_of_two()
}

/// True when 2-region decode can fuse `ik_attn_combine_hfull` (`total_nch <= MAX_COMBINE_HFULL_NCH`,
/// non-Q8 store). Prefer [`can_combine_2region_hfull_for_store`] when store type is known.
pub fn can_combine_2region_hfull(
    g: &Geometry,
    shared_len: u32,
    pos0: u32,
    rows: u32,
    max_depth: Option<u32>,
) -> bool {
    can_combine_2region_hfull_for_store(g, shared_len, pos0, rows, max_depth, false)
}

/// Phase A of 2-region shared-prefix decode attention: scores `rows` (`1..=MAX_BATCH_DECODE_ROWS`)
/// packed query rows against `[0..key_end)` of `shared_src` in ONE pass over DRAM, writing
/// `[rows, hq, nch_a, hd + 2]` F32 chunk partials to `part_out`.
#[allow(clippy::too_many_arguments)]
pub fn decode_shared_prefix_part<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    shared_src: &KvSrc<B>,
    key_end: u32,
    q: &View<B>,
    r: &View<B>,
    relp: &View<B>,
    row_pos: &View<B>,
    rows: u32,
    part_out: &View<B>,
) -> Result<()> {
    g.group()?;
    if g.window != 0 {
        return Err(shape(
            "shared-prefix decode requires full attention (window == 0)".into(),
        ));
    }
    if !(1..=MAX_BATCH_DECODE_ROWS).contains(&rows) || key_end == 0 {
        return Err(shape(format!(
            "decode_shared_prefix_part rows={rows} key_end={key_end}"
        )));
    }
    if shared_src.origin != 0 || key_end > shared_src.cap {
        return Err(shape(format!(
            "shared_src holds {} from {}, need 0..{key_end}",
            shared_src.cap, shared_src.origin
        )));
    }
    check_kv_src(g, shared_src, "shared k")?;
    let n = u64::from(rows);
    float("q", q, n * u64::from(g.hq) * u64::from(g.hd))?;
    float("r", r, n * u64::from(g.hq) * u64::from(g.dr))?;
    float("relp", relp, u64::from(g.dr) * u64::from(g.rel_len))?;
    exact("row_pos", row_pos, Elem::U32, n)?;
    let chunk_a = adaptive_full_chunk(key_end, shared_src.scales.is_some());
    let nch_a = key_end.div_ceil(chunk_a);
    let plen = n * u64::from(g.hq) * u64::from(nch_a) * (u64::from(g.hd) + 2);
    exact("part_out", part_out, Elem::F32, plen)?;

    if can_use_nax2_q8(kit, g, shared_src) {
        run_nax2_part_shared(
            kit, batch, g, shared_src, q, r, relp, row_pos, rows, chunk_a, key_end, nch_a, part_out,
        )
    } else if can_use_decode_simd(g, shared_src, rows.min(16)) {
        run_decode_simd_shared(
            kit, batch, g, shared_src, q, r, relp, row_pos, rows, chunk_a, key_end, nch_a, part_out,
        )
    } else {
        run_part_range(
            kit,
            batch,
            g,
            shared_src,
            q,
            r,
            relp,
            EitherPos0::RowPos(row_pos),
            rows,
            None,
            chunk_a,
            0,
            nch_a,
            0,
            Some(key_end),
            part_out,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn run_phase_b_and_fold<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    shared_part_slice: &View<B>,
    nch_a: u32,
    priv_src: &KvSrc<B>,
    key_start: u32,
    inp: &AttnIn<'_, B>,
    pos0: u32,
    rows: u32,
    tree: Option<&crate::tree::TreeRun<'_, B>>,
) -> Result<View<B>> {
    g.group()?;
    if g.window != 0 {
        return Err(shape(
            "2-region decode requires full attention (window == 0)".into(),
        ));
    }
    if !(1..=MAX_DECODE_ROWS).contains(&rows) || key_start == 0 || pos0 < key_start {
        return Err(shape(format!(
            "2-region phase B invalid rows={rows} pos0={pos0} key_start={key_start}"
        )));
    }
    let n = u64::from(rows);
    let (hq, hd) = (u64::from(g.hq), u64::from(g.hd));
    float("q", inp.q, n * hq * hd)?;
    float("r", inp.r, n * hq * u64::from(g.dr))?;
    float("relp", inp.relp, u64::from(g.dr) * u64::from(g.rel_len))?;
    float("sink", inp.sink, n * hq)?;
    if let Some(gt) = inp.gate {
        float("gate", gt, n * hq * hd)?;
    }
    check_kv_src(g, priv_src, "private k")?;
    let last = match tree {
        Some(tr) => pos0 + tr.max_depth,
        None => pos0 + rows - 1,
    };
    if u64::from(key_start) < u64::from(priv_src.origin)
        || u64::from(last) - u64::from(priv_src.origin) + 1 > u64::from(priv_src.cap)
    {
        return Err(shape(format!(
            "2-region phase B keys {key_start}..={last} exceed private source ({} from {})",
            priv_src.cap, priv_src.origin
        )));
    }
    let len_a = n * hq * u64::from(nch_a) * (hd + 2);
    exact("shared_part_slice", shared_part_slice, Elem::F32, len_a)?;

    let tail_visible = last - key_start + 1;
    let chunk_b = chunk_for_context(g.window, tail_visible, priv_src.scales.is_some());
    let c0_b = key_start / chunk_b;
    let nch_b = last / chunk_b - c0_b + 1;
    let len_b = n * hq * u64::from(nch_b) * (hd + 2);
    let part_b = kit.scratch(batch, Elem::F32, len_b)?;
    if can_use_nax2_q8(kit, g, priv_src) {
        run_nax2_part(
            kit, batch, g, priv_src, inp, pos0, rows, tree, chunk_b, c0_b, nch_b, key_start, false,
            &part_b,
        )?;
    } else if can_use_decode_simd(g, priv_src, rows) {
        run_decode_simd(
            kit, batch, g, priv_src, inp, pos0, rows, tree, chunk_b, c0_b, nch_b, key_start, false,
            &part_b,
        )?;
    } else {
        run_part_range(
            kit,
            batch,
            g,
            priv_src,
            inp.q,
            inp.r,
            inp.relp,
            EitherPos0::Pos0(pos0),
            rows,
            tree,
            chunk_b,
            c0_b,
            nch_b,
            key_start,
            None,
            &part_b,
        )?;
    }
    let part_folded = kit.scratch(batch, Elem::F32, n * hq * (hd + 2))?;
    run_part_fold(
        kit,
        batch,
        g,
        shared_part_slice,
        nch_a,
        &part_b,
        nch_b,
        rows,
        &part_folded,
    )?;
    Ok(part_folded)
}

/// Phase B + combine of 2-region decode attention writing `out` `[rows, hq, hd]` BF16/F32.
#[allow(clippy::too_many_arguments)]
pub fn decode_2region_combine<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    shared_part_slice: &View<B>,
    nch_a: u32,
    priv_src: &KvSrc<B>,
    key_start: u32,
    inp: &AttnIn<'_, B>,
    pos0: u32,
    rows: u32,
    tree: Option<&crate::tree::TreeRun<'_, B>>,
    out: &View<B>,
) -> Result<()> {
    let oe = float(
        "out",
        out,
        u64::from(rows) * u64::from(g.hq) * u64::from(g.hd),
    )?;
    if !matches!(oe, Elem::BF16 | Elem::F32) {
        return Err(ops::OpsError::BadType {
            what: "out",
            elem: oe,
        });
    }
    let part_folded = run_phase_b_and_fold(
        kit,
        batch,
        g,
        shared_part_slice,
        nch_a,
        priv_src,
        key_start,
        inp,
        pos0,
        rows,
        tree,
    )?;
    run_combine(kit, batch, g, &part_folded, inp, rows, 1, oe, out)
}

/// Phase B + fused `ik_attn_combine_hfull` writing HR-NAX `o_proj` rotated `(x_rot, c_out)`.
#[allow(clippy::too_many_arguments)]
pub fn decode_2region_combine_with_hfull<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    shared_part_slice: &View<B>,
    nch_a: u32,
    priv_src: &KvSrc<B>,
    key_start: u32,
    inp: &AttnIn<'_, B>,
    pos0: u32,
    rows: u32,
    tree: Option<&crate::tree::TreeRun<'_, B>>,
    su_inv: &View<B>,
    x_rot: &View<B>,
    c_out: &View<B>,
) -> Result<()> {
    let k_dim = g.hq * g.hd;
    if !can_combine_2region_hfull_for_store(
        g,
        key_start,
        pos0,
        rows,
        tree.map(|t| t.max_depth),
        priv_src.scales.is_some(),
    ) {
        return Err(shape(format!(
            "decode_2region_combine_with_hfull unsupported geometry/nch: {g:?} key_start={key_start} pos0={pos0} rows={rows}"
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
    let part_folded = run_phase_b_and_fold(
        kit,
        batch,
        g,
        shared_part_slice,
        nch_a,
        priv_src,
        key_start,
        inp,
        pos0,
        rows,
        tree,
    )?;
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
            Arg::Buf(&part_folded),
            Arg::Buf(inp.sink),
            Arg::Buf(inp.gate.unwrap_or(inp.q)),
            Arg::Buf(su_inv),
            Arg::scalar_u32(1),
        ],
        &[x_rot, c_out],
        [
            count(
                "attention combine hfull 2region",
                u64::from(rows) * u64::from(tg),
            )?,
            1,
            1,
        ],
        [tg, 1, 1],
    )
}

fn upload_row_pos<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    pos0: u32,
    rows: u32,
    depths: Option<&[u32]>,
) -> Result<View<B>> {
    let mut rp = Vec::with_capacity(rows as usize);
    for r in 0..rows as usize {
        let d = depths.map_or(r as u32, |ds| ds[r]);
        rp.push(pos0 + d);
    }
    let view = kit.scratch(batch, Elem::U32, u64::from(rows))?;
    kit.backend()
        .write(&view.buf, view.offset, &gpu_rt::elem::host::u32_bytes(&rp))?;
    Ok(view)
}

/// Single-slot 2-region decode convenience wrapper (Phase A over `shared_src [0..shared_len)` +
/// Phase B over `priv_src [shared_len..]` + online-softmax combine).
#[allow(clippy::too_many_arguments)]
pub fn decode_2region<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    shared_src: &KvSrc<B>,
    shared_len: u32,
    priv_src: &KvSrc<B>,
    inp: &AttnIn<'_, B>,
    pos0: u32,
    rows: u32,
    out: &View<B>,
) -> Result<()> {
    let row_pos = upload_row_pos(kit, batch, pos0, rows, None)?;
    let nch_a = decode_shared_prefix_nch_for_store(shared_len, shared_src.scales.is_some());
    let plen = u64::from(rows) * u64::from(g.hq) * u64::from(nch_a) * (u64::from(g.hd) + 2);
    let part_a = kit.scratch(batch, Elem::F32, plen)?;
    decode_shared_prefix_part(
        kit, batch, g, shared_src, shared_len, inp.q, inp.r, inp.relp, &row_pos, rows, &part_a,
    )?;
    decode_2region_combine(
        kit, batch, g, &part_a, nch_a, priv_src, shared_len, inp, pos0, rows, None, out,
    )
}

/// Single-slot 2-region branching tree decode convenience wrapper.
#[allow(clippy::too_many_arguments)]
pub fn decode_2region_tree<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    shared_src: &KvSrc<B>,
    shared_len: u32,
    priv_src: &KvSrc<B>,
    inp: &AttnIn<'_, B>,
    pos0: u32,
    rows: u32,
    tree: &crate::tree::TreeRun<'_, B>,
    depths_host: &[u32],
    out: &View<B>,
) -> Result<()> {
    let row_pos = upload_row_pos(kit, batch, pos0, rows, Some(depths_host))?;
    let nch_a = decode_shared_prefix_nch_for_store(shared_len, shared_src.scales.is_some());
    let plen = u64::from(rows) * u64::from(g.hq) * u64::from(nch_a) * (u64::from(g.hd) + 2);
    let part_a = kit.scratch(batch, Elem::F32, plen)?;
    decode_shared_prefix_part(
        kit, batch, g, shared_src, shared_len, inp.q, inp.r, inp.relp, &row_pos, rows, &part_a,
    )?;
    decode_2region_combine(
        kit,
        batch,
        g,
        &part_a,
        nch_a,
        priv_src,
        shared_len,
        inp,
        pos0,
        rows,
        Some(tree),
        out,
    )
}

/// 2-region prefill attention over `shared_src [0..shared_len)` followed by `priv_src [shared_len..]`
/// (for continuing a prefill after a shared-prefix cross-slot fork).
#[allow(clippy::too_many_arguments)]
pub fn prefill_2region<B: Backend>(
    kit: &Kit<B>,
    batch: &mut B::Batch,
    g: &Geometry,
    shared_src: &KvSrc<B>,
    shared_len: u32,
    priv_src: &KvSrc<B>,
    inp: &AttnIn<'_, B>,
    pos0: u32,
    rows: u32,
    out: &View<B>,
) -> Result<()> {
    let grp = g.group()?;
    if !(1..=MAX_PREFILL_ROWS).contains(&rows) || shared_len == 0 || pos0 < shared_len {
        return Err(shape(format!(
            "prefill_2region invalid rows={rows} pos0={pos0} shared_len={shared_len}"
        )));
    }
    if g.window != 0 {
        return Err(shape(
            "prefill_2region requires full attention (window == 0)".into(),
        ));
    }
    let n = u64::from(rows);
    let (hq, hd) = (u64::from(g.hq), u64::from(g.hd));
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
    let se_shared = check_kv_src(g, shared_src, "shared k")?;
    let se_priv = check_kv_src(g, priv_src, "private k")?;
    if se_shared != se_priv || shared_src.origin != 0 || shared_len > shared_src.cap {
        return Err(shape(
            "prefill_2region mismatched shared/private sources".into(),
        ));
    }
    let last = u64::from(pos0) + n - 1;
    if u64::from(shared_len) < u64::from(priv_src.origin)
        || last - u64::from(priv_src.origin) + 1 > u64::from(priv_src.cap)
    {
        return Err(shape(format!(
            "prefill_2region keys {shared_len}..={last} exceed private source ({} from {})",
            priv_src.cap, priv_src.origin
        )));
    }
    if kit.has_nax() && g.hd == 128 && g.dr <= 16 && grp <= 16 {
        return run_nax2_prefill_inner(
            kit,
            batch,
            g,
            Some((shared_len, shared_src)),
            priv_src,
            inp,
            pos0,
            rows,
            se_priv,
            oe,
            out,
        );
    }
    // Non-NAX / small-hd fallback: stitch [0..=last] into scratch and run `prefill`.
    let tot_rows = (last + 1) as u32;
    let kv_row = u64::from(g.hkv) * hd;
    let sk = kit.scratch(batch, se_priv, u64::from(tot_rows) * kv_row)?;
    let sv = kit.scratch(batch, se_priv, u64::from(tot_rows) * kv_row)?;
    let sh_elems = u64::from(shared_len) * kv_row;
    kit.ops.copy(
        batch,
        &shared_src.k.slice(0, sh_elems),
        &sk.slice(0, sh_elems),
    )?;
    kit.ops.copy(
        batch,
        &shared_src.v.slice(0, sh_elems),
        &sv.slice(0, sh_elems),
    )?;
    let priv_rows = u64::from(tot_rows - shared_len);
    let priv_off = u64::from(shared_len - priv_src.origin) * kv_row;
    let priv_elems = priv_rows * kv_row;
    kit.ops.copy(
        batch,
        &priv_src.k.slice(priv_off, priv_elems),
        &sk.slice(sh_elems, priv_elems),
    )?;
    kit.ops.copy(
        batch,
        &priv_src.v.slice(priv_off, priv_elems),
        &sv.slice(sh_elems, priv_elems),
    )?;
    let scales = match (&shared_src.scales, &priv_src.scales) {
        (Some(ssc), Some(psc)) => {
            let sc_row = kv_row / u64::from(ssc.group);
            let sksc = kit.scratch(batch, Elem::F32, u64::from(tot_rows) * sc_row)?;
            let svsc = kit.scratch(batch, Elem::F32, u64::from(tot_rows) * sc_row)?;
            let sh_sc = u64::from(shared_len) * sc_row;
            kit.ops
                .copy(batch, &ssc.k.slice(0, sh_sc), &sksc.slice(0, sh_sc))?;
            kit.ops
                .copy(batch, &ssc.v.slice(0, sh_sc), &svsc.slice(0, sh_sc))?;
            let p_sc_off = u64::from(shared_len - priv_src.origin) * sc_row;
            let p_sc_elems = priv_rows * sc_row;
            kit.ops.copy(
                batch,
                &psc.k.slice(p_sc_off, p_sc_elems),
                &sksc.slice(sh_sc, p_sc_elems),
            )?;
            kit.ops.copy(
                batch,
                &psc.v.slice(p_sc_off, p_sc_elems),
                &svsc.slice(sh_sc, p_sc_elems),
            )?;
            Some(Q8Scales {
                k: sksc,
                v: svsc,
                group: ssc.group,
            })
        }
        _ => None,
    };
    let merged = KvSrc {
        k: sk,
        v: sv,
        cap: tot_rows,
        origin: 0,
        scales,
    };
    prefill(kit, batch, g, &merged, inp, pos0, rows, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_and_resolve_full_chunk_overrides() {
        assert_eq!(parse_full_chunk_val(None), None);
        assert_eq!(parse_full_chunk_val(Some("128")), None);
        assert_eq!(parse_full_chunk_val(Some("256")), None);
        assert_eq!(parse_full_chunk_val(Some("512")), Some(512));
        assert_eq!(parse_full_chunk_val(Some("1024")), Some(1024));
        assert_eq!(parse_full_chunk_val(Some("2048")), Some(2048));
        assert_eq!(parse_full_chunk_val(Some("4096")), Some(4096));
        assert_eq!(parse_full_chunk_val(Some("8192")), None);
        assert_eq!(parse_full_chunk_val(Some("abc")), None);

        // No override -> pure tier schedule.
        assert_eq!(resolve_full_chunk(32_768, false, None, None), 512);
        assert_eq!(resolve_full_chunk(32_769, false, None, None), 1024);
        assert_eq!(resolve_full_chunk(65_536, true, None, None), 1024);
        assert_eq!(resolve_full_chunk(65_537, true, None, None), 2048);
        assert_eq!(resolve_full_chunk(131_072, false, None, None), 2048);
        assert_eq!(resolve_full_chunk(131_073, true, None, None), 4096);

        // IK_ATTN_CHUNK_FULL overrides both Q8 and non-Q8.
        assert_eq!(resolve_full_chunk(262_144, false, None, Some(512)), 512);
        assert_eq!(resolve_full_chunk(262_144, true, None, Some(512)), 512);

        // IK_ATTN_CHUNK_Q8 overrides Q8 only and takes priority over IK_ATTN_CHUNK_FULL for Q8.
        assert_eq!(resolve_full_chunk(1024, true, Some(2048), Some(512)), 2048);
        assert_eq!(
            resolve_full_chunk(262_144, false, Some(2048), Some(512)),
            512
        );
        assert_eq!(resolve_full_chunk(1024, false, Some(2048), None), 512);
        assert_eq!(resolve_full_chunk(262_144, false, Some(2048), None), 4096);
    }

    #[test]
    fn resolve_full_chunks_for_ctx_tiers_and_overrides() {
        assert!(resolve_full_chunks_for_ctx(0, true, None, None).is_empty());
        assert_eq!(resolve_full_chunks_for_ctx(1, true, None, None), vec![512]);
        assert_eq!(
            resolve_full_chunks_for_ctx(32_768, true, None, None),
            vec![512]
        );
        assert_eq!(
            resolve_full_chunks_for_ctx(32_769, true, None, None),
            vec![512, 1024]
        );
        assert_eq!(
            resolve_full_chunks_for_ctx(65_536, false, None, None),
            vec![512, 1024]
        );
        assert_eq!(
            resolve_full_chunks_for_ctx(65_537, false, None, None),
            vec![512, 1024, 2048]
        );
        assert_eq!(
            resolve_full_chunks_for_ctx(131_072, true, None, None),
            vec![512, 1024, 2048]
        );
        assert_eq!(
            resolve_full_chunks_for_ctx(131_073, true, None, None),
            vec![512, 1024, 2048, 4096]
        );
        assert_eq!(
            resolve_full_chunks_for_ctx(262_144, true, None, None),
            vec![512, 1024, 2048, 4096]
        );
        // Env override collapses warmup list to the pinned single chunk.
        assert_eq!(
            resolve_full_chunks_for_ctx(262_144, true, Some(512), None),
            vec![512]
        );
        assert_eq!(
            resolve_full_chunks_for_ctx(262_144, false, Some(512), None),
            vec![512, 1024, 2048, 4096]
        );
        assert_eq!(
            resolve_full_chunks_for_ctx(262_144, false, None, Some(2048)),
            vec![2048]
        );
    }
}
