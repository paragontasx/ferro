//! Clean-room Metal 4 kernel definitions for `hrnax-kernels`.

use gpu_rt::{KernelDef, Lang};

const MPP_HEADER: &str = "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace mpp::tensor_ops;\n";
const MOE_PREFILL_NAX_HELPER: &str = "\
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n\
using namespace mpp::tensor_ops;\n\
\n\
template <int SUB_TM, int TN, int NSG, typename TB, typename OutT>\n\
inline void hrnax_moe_run_nax_tile(\n\
    device half* x_raw,\n\
    TB B,\n\
    device OutT* out_tile,\n\
    const device half* s_exp,\n\
    const device float* c_tile,\n\
    int n0,\n\
    int n_dim,\n\
    int k_dim,\n\
    int rows_e) {\n\
  using TA = tensor<device half, dextents<int32_t, 2>, tensor_inline>;\n\
  constexpr auto desc = matmul2d_descriptor(\n\
      SUB_TM, TN, static_cast<int>(dynamic_extent), false, true, false,\n\
      matmul2d_descriptor::mode::multiply);\n\
  matmul2d<desc, execution_simdgroups<NSG>> op;\n\
  TA A(x_raw, dextents<int32_t, 2>(k_dim, rows_e));\n\
  auto mB = B.slice(0, n0);\n\
  auto acc = op.template get_destination_cooperative_tensor<TA, TB, float>();\n\
  op.run(A, mB, acc);\n\
  if constexpr (metal::is_same_v<OutT, float>) {\n\
    using TC = tensor<device float, dextents<int32_t, 2>, tensor_inline>;\n\
    TC C(out_tile, dextents<int32_t, 2>(n_dim, rows_e));\n\
    auto mC = C.slice(n0, 0);\n\
    #pragma unroll\n\
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {\n\
      if (acc.is_valid_element(i)) {\n\
        const auto idx = acc.get_multidimensional_index(i);\n\
        const int ni = n0 + int(idx[0]);\n\
        const int mi = int(idx[1]);\n\
        if (ni < n_dim && mi < rows_e) {\n\
          acc[i] = fma(float(s_exp[ni]), acc[i] + c_tile[mi], 0.0f);\n\
        }\n\
      }\n\
    }\n\
    acc.store(mC);\n\
  } else {\n\
    #pragma unroll\n\
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {\n\
      if (acc.is_valid_element(i)) {\n\
        const auto idx = acc.get_multidimensional_index(i);\n\
        const int ni = n0 + int(idx[0]);\n\
        const int mi = int(idx[1]);\n\
        if (ni < n_dim && mi < rows_e) {\n\
          out_tile[ulong(mi) * ulong(n_dim) + ulong(ni)] =\n\
              OutT(fma(float(s_exp[ni]), acc[i] + c_tile[mi], 0.0f));\n\
        }\n\
      }\n\
    }\n\
  }\n\
}\n\
template <int SUB_TM, int TN, int NSG, typename TB>\n\
inline void hrnax_moe_run_bucket_nax_tile(\n\
    device half* x_raw,\n\
    TB B,\n\
    device float* out,\n\
    const device half* s_exp,\n\
    const device float* c_tile,\n\
    const threadgroup uint* tg_out,\n\
    int n0,\n\
    int n_dim,\n\
    int k_dim,\n\
    int rows_e) {\n\
  using TA = tensor<device half, dextents<int32_t, 2>, tensor_inline>;\n\
  constexpr auto desc = matmul2d_descriptor(\n\
      SUB_TM, TN, static_cast<int>(dynamic_extent), false, true, false,\n\
      matmul2d_descriptor::mode::multiply);\n\
  matmul2d<desc, execution_simdgroups<NSG>> op;\n\
  TA A(x_raw, dextents<int32_t, 2>(k_dim, rows_e));\n\
  auto mB = B.slice(0, n0);\n\
  auto acc = op.template get_destination_cooperative_tensor<TA, TB, float>();\n\
  op.run(A, mB, acc);\n\
  #pragma unroll\n\
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {\n\
    if (acc.is_valid_element(i)) {\n\
      const auto idx = acc.get_multidimensional_index(i);\n\
      const int ni = n0 + int(idx[0]);\n\
      const int mi = int(idx[1]);\n\
      if (ni < n_dim && mi < rows_e) {\n\
        const uint slot = tg_out[mi];\n\
        out[ulong(slot) * ulong(n_dim) + ulong(ni)] = fma(float(s_exp[ni]), acc[i] + c_tile[mi], 0.0f);\n\
      }\n\
    }\n\
  }\n\
}\n";
const HFULL_HELPERS: &str = include_str!("../msl/hfull_helpers.metal");
const T4_ROW_HELPERS: &str = include_str!("../msl/t4_row_helpers.metal");
const T6_ROW_HELPERS: &str = include_str!("../msl/t6_row_helpers.metal");
const T6_NAX_HELPERS: &str = include_str!("../msl/t6_nax_helpers.metal");
const MOE_I8_NAX_HELPERS: &str = include_str!("../msl/moe_i8_nax_helpers.metal");
const MOE_I8_BLK_NAX_HELPERS: &str = include_str!("../msl/moe_i8_blk_nax_helpers.metal");
const DL1_ROW_HELPERS: &str = include_str!("../msl/dl1_row_helpers.metal");
const DL1_NAX_HELPERS: &str = include_str!("../msl/dl1_nax_helpers.metal");
const T8_ROW_HELPERS: &str = include_str!("../msl/t8_row_helpers.metal");
const MOE_REDUCE_HELPERS: &str = "\
template <typename InT>\n\
inline float4 hrnax_load_f4(const device InT* p, ulong idx) {\n\
  const device vec<InT, 4>* dn4 = reinterpret_cast<const device vec<InT, 4>*>(p);\n\
  return float4(dn4[idx]);\n\
}\n\
inline void hrnax_store_f4(device float* p, float4 v) {\n\
  *reinterpret_cast<device float4*>(p) = v;\n\
}\n\
inline void hrnax_store_f4(device float16_t* p, float4 v) {\n\
  *reinterpret_cast<device half4*>(p) = half4(v);\n\
}\n\
inline void hrnax_store_f4(device bfloat16_t* p, float4 v) {\n\
  *reinterpret_cast<device bfloat4*>(p) = bfloat4(v);\n\
}\n\
template <int PASSES>\n\
inline void hrnax_store_planes_f4(device float* dst, ulong, float4 r) {\n\
  *reinterpret_cast<device float4*>(dst) = r;\n\
}\n\
template <int PASSES>\n\
inline void hrnax_store_planes_f4(device float16_t* dst, ulong plane, float4 r) {\n\
  const half4 p0 = half4(r);\n\
  *reinterpret_cast<device half4*>(dst) = p0;\n\
  if constexpr (PASSES >= 2) {\n\
    r = r - float4(p0);\n\
    const half4 p1 = half4(r);\n\
    *reinterpret_cast<device half4*>(dst + plane) = p1;\n\
    if constexpr (PASSES >= 3) {\n\
      r = r - float4(p1);\n\
      *reinterpret_cast<device half4*>(dst + 2ul * plane) = half4(r);\n\
    }\n\
  }\n\
}\n\
template <int PASSES>\n\
inline void hrnax_store_planes_f4(device bfloat16_t* dst, ulong plane, float4 r) {\n\
  const bfloat4 p0 = bfloat4(r);\n\
  *reinterpret_cast<device bfloat4*>(dst) = p0;\n\
  if constexpr (PASSES >= 2) {\n\
    r = r - float4(p0);\n\
    const bfloat4 p1 = bfloat4(r);\n\
    *reinterpret_cast<device bfloat4*>(dst + plane) = p1;\n\
    if constexpr (PASSES >= 3) {\n\
      r = r - float4(p1);\n\
      *reinterpret_cast<device bfloat4*>(dst + 2ul * plane) = bfloat4(r);\n\
    }\n\
  }\n\
}\n";
const STATIC_CONV_M1_HELPER: &str = "\
#pragma clang fp contract(off)\n\
template <typename ConvWT>\n\
inline float hrnax_static_conv_resid_m1(\n\
    float m_val,\n\
    const device float* tail,\n\
    const device ConvWT* conv_w,\n\
    const device float* resid,\n\
    uint n,\n\
    uint n_u,\n\
    uint conv_k,\n\
    float conv_div) {\n\
  const uint keep = conv_k - 1u;\n\
  float acc = 0.0f;\n\
  for (uint j = 0u; j < keep; ++j) {\n\
    acc += float(conv_w[size_t(n) * conv_k + j]) * tail[size_t(j) * n_u + n];\n\
  }\n\
  acc += float(conv_w[size_t(n) * conv_k + keep]) * m_val;\n\
  const float val = (acc + m_val) / conv_div;\n\
  return float(resid[n]) + val;\n\
}\n";

pub const FAM_RMS_HFULL: &str = "hrnax_rms_hfull";
pub const FAM_HFULL_ONLY: &str = "hrnax_hfull_only";
pub const FAM_HFULL_ONLY_MULTI: &str = "hrnax_hfull_only_multi";
pub const FAM_HFULL_ROT_F32: &str = "hrnax_hfull_rot_f32";
pub const FAM_MID_SOFTCAP_HFULL: &str = "hrnax_mid_softcap_hfull";
pub const FAM_T8_DECODE_ROW: &str = "hrnax_t8_decode_row";
pub const FAM_T8_DECODE_ROW_SOFTCAP: &str = "hrnax_t8_decode_row_softcap";
pub const FAM_T8_DECODE_MULTI: &str = "hrnax_t8_decode_multi";
pub const FAM_T4_DECODE_ROW: &str = "hrnax_t4_decode_row";
pub const FAM_T4_DECODE_MULTI: &str = "hrnax_t4_decode_multi";
pub const FAM_HEAD_ZIPF_SOFTCAP: &str = "hrnax_head_zipf_softcap";
pub const FAM_ZIPF_SCATTER_SOFTCAP: &str = "hrnax_zipf_scatter_softcap";
pub const FAM_T8_PREFILL_NAX: &str = "hrnax_t8_prefill_row_nax";
pub const FAM_T8_PREFILL_NAX_SOFTCAP: &str = "hrnax_t8_prefill_row_nax_softcap";
pub const FAM_T4_PREFILL_NAX: &str = "hrnax_t4_prefill_row_nax";
pub const FAM_MOE_BUCKET_PLAN: &str = "hrnax_moe_bucket_plan";
pub const FAM_T4_MOE_M1_ROW: &str = "hrnax_t4_moe_m1_row";
pub const FAM_T8_MOE_M1_ROW: &str = "hrnax_t8_moe_m1_row";
pub const FAM_T4_MOE_M1_DOWN_CONV: &str = "hrnax_t4_moe_m1_down_reduce_conv";
pub const FAM_T8_MOE_M1_DOWN_CONV: &str = "hrnax_t8_moe_m1_down_reduce_conv";
pub const FAM_T4_MOE_BUCKET_ROW: &str = "hrnax_t4_moe_bucket_row";
pub const FAM_T8_MOE_BUCKET_ROW: &str = "hrnax_t8_moe_bucket_row";
pub const FAM_MOE_REDUCE: &str = "hrnax_moe_reduce";
pub const FAM_MOE_REDUCE_CONV_RESID: &str = "hrnax_moe_reduce_conv_resid";
pub const FAM_MOE_REDUCE_CONV_RESID_MULTI: &str = "hrnax_moe_reduce_conv_resid_multi";
pub const FAM_MOE_TILE_PLAN: &str = "hrnax_moe_tile_plan";
pub const FAM_MOE_GATHER_ROT: &str = "hrnax_moe_gather_rot";
pub const FAM_T4_MOE_PREFILL_NAX: &str = "hrnax_t4_moe_prefill_row_nax";
pub const FAM_T4_MOE_PREFILL_GUMID: &str = "hrnax_t4_moe_prefill_gumid";
pub const FAM_T8_MOE_PREFILL_NAX: &str = "hrnax_t8_moe_prefill_row_nax";
pub const FAM_T4_MOE_SORTED_SIMD: &str = "hrnax_t4_moe_sorted_simd";
pub const FAM_T8_MOE_SORTED_SIMD: &str = "hrnax_t8_moe_sorted_simd";
pub const FAM_MOE_SCATTER_REDUCE: &str = "hrnax_moe_scatter_reduce";
pub const FAM_MOE_HOT_PLAN: &str = "hrnax_moe_hot_plan";
pub const FAM_MOE_HOT_GATHER: &str = "hrnax_moe_hot_gather";
pub const FAM_T4_MOE_BUCKET_NAX: &str = "hrnax_t4_moe_bucket_nax";
pub const FAM_T8_MOE_BUCKET_NAX: &str = "hrnax_t8_moe_bucket_nax";

pub fn rms_hfull() -> KernelDef {
    KernelDef {
        name: FAM_RMS_HFULL,
        lang: Lang::Msl,
        header: HFULL_HELPERS.into(),
        body: include_str!("../msl/rms_hfull.metal").into(),
        inputs: vec!["x", "w", "su_inv", "eps"],
        outputs: vec!["y", "c_out"],
    }
}

pub fn hfull_only() -> KernelDef {
    KernelDef {
        name: FAM_HFULL_ONLY,
        lang: Lang::Msl,
        header: HFULL_HELPERS.into(),
        body: include_str!("../msl/hfull_only.metal").into(),
        inputs: vec!["x", "su_inv"],
        outputs: vec!["y", "c_out"],
    }
}

pub fn hfull_only_multi(groups: usize) -> KernelDef {
    let (inputs, outputs) = match groups {
        2 => (vec!["x0", "su0", "x1", "su1"], vec!["y0", "c0", "y1", "c1"]),
        3 => (
            vec!["x0", "su0", "x1", "su1", "x2", "su2"],
            vec!["y0", "c0", "y1", "c1", "y2", "c2"],
        ),
        _ => panic!("hfull_only_multi supports 2 or 3 groups, got {groups}"),
    };
    KernelDef {
        name: FAM_HFULL_ONLY_MULTI,
        lang: Lang::Msl,
        header: format!("#define HRNAX_HFULL_GROUPS {groups}\n{HFULL_HELPERS}"),
        body: include_str!("../msl/hfull_only_multi.metal").into(),
        inputs,
        outputs,
    }
}

pub fn mid_softcap_hfull() -> KernelDef {
    KernelDef {
        name: FAM_MID_SOFTCAP_HFULL,
        lang: Lang::Msl,
        header: HFULL_HELPERS.into(),
        body: include_str!("../msl/mid_softcap_hfull.metal").into(),
        inputs: vec!["gu", "slot_experts", "down_su", "gate_cap", "up_cap"],
        outputs: vec!["y", "c_out"],
    }
}

pub fn t8_decode_row() -> KernelDef {
    KernelDef {
        name: FAM_T8_DECODE_ROW,
        lang: Lang::Msl,
        header: T8_ROW_HELPERS.into(),
        body: include_str!("../msl/t8_decode_row.metal").into(),
        inputs: vec!["x", "c", "w", "s", "m_dim", "n_dim"],
        outputs: vec!["out"],
    }
}

pub fn t8_decode_row_softcap() -> KernelDef {
    KernelDef {
        name: FAM_T8_DECODE_ROW_SOFTCAP,
        lang: Lang::Msl,
        header: T8_ROW_HELPERS.into(),
        body: include_str!("../msl/t8_decode_row_softcap.metal").into(),
        inputs: vec!["x", "c", "w", "s", "m_dim", "keep_dim", "cap"],
        outputs: vec!["out"],
    }
}

pub fn t8_decode_multi(count: usize) -> KernelDef {
    let (inputs, outputs) = match count {
        2 => (
            vec!["x0", "c0", "w0", "s0", "x1", "c1", "w1", "s1", "m_dim"],
            vec!["out0", "out1"],
        ),
        3 => (
            vec![
                "x0", "c0", "w0", "s0", "x1", "c1", "w1", "s1", "x2", "c2", "w2", "s2", "m_dim",
            ],
            vec!["out0", "out1", "out2"],
        ),
        4 => (
            vec![
                "x0", "c0", "w0", "s0", "x1", "c1", "w1", "s1", "x2", "c2", "w2", "s2", "x3", "c3",
                "w3", "s3", "m_dim",
            ],
            vec!["out0", "out1", "out2", "out3"],
        ),
        5 => (
            vec![
                "x0", "c0", "w0", "s0", "x1", "c1", "w1", "s1", "x2", "c2", "w2", "s2", "x3", "c3",
                "w3", "s3", "x4", "c4", "w4", "s4", "m_dim",
            ],
            vec!["out0", "out1", "out2", "out3", "out4"],
        ),
        _ => panic!("t8_decode_multi supports 2..=5 projections, got {count}"),
    };
    KernelDef {
        name: FAM_T8_DECODE_MULTI,
        lang: Lang::Msl,
        header: format!("#define HRNAX_MULTI_COUNT {count}\n{T8_ROW_HELPERS}"),
        body: include_str!("../msl/hrnax_t8_decode_multi.metal").into(),
        inputs,
        outputs,
    }
}

pub fn t4_decode_row() -> KernelDef {
    KernelDef {
        name: FAM_T4_DECODE_ROW,
        lang: Lang::Msl,
        header: T4_ROW_HELPERS.into(),
        body: include_str!("../msl/t4_decode_row.metal").into(),
        inputs: vec!["x", "c", "w", "s", "m_dim", "n_dim"],
        outputs: vec!["out"],
    }
}

pub fn t4_decode_multi(count: usize) -> KernelDef {
    let base = t8_decode_multi(count);
    KernelDef {
        name: FAM_T4_DECODE_MULTI,
        lang: Lang::Msl,
        header: format!("#define HRNAX_MULTI_COUNT {count}\n{T4_ROW_HELPERS}"),
        body: include_str!("../msl/hrnax_t4_decode_multi.metal").into(),
        inputs: base.inputs,
        outputs: base.outputs,
    }
}

pub fn head_zipf_softcap() -> KernelDef {
    KernelDef {
        name: FAM_HEAD_ZIPF_SOFTCAP,
        lang: Lang::Msl,
        header: format!("{T4_ROW_HELPERS}\n{DL1_ROW_HELPERS}"),
        body: include_str!("../msl/hrnax_head_zipf_softcap.metal").into(),
        inputs: vec![
            "x", "c", "w_t8", "s_t8", "w_t4", "s_t4", "perm", "dl1_lut", "m_dim", "n8_dim",
            "n4_dim", "keep_dim", "cap",
        ],
        outputs: vec!["out"],
    }
}

pub fn zipf_scatter_softcap() -> KernelDef {
    KernelDef {
        name: FAM_ZIPF_SCATTER_SOFTCAP,
        lang: Lang::Msl,
        header: String::new(),
        body: include_str!("../msl/hrnax_zipf_scatter_softcap.metal").into(),
        inputs: vec![
            "t8_raw", "t4_raw", "perm", "n8_dim", "n4_dim", "keep_dim", "cap", "m_dim",
        ],
        outputs: vec!["out"],
    }
}

pub fn hfull_rot_f32() -> KernelDef {
    KernelDef {
        name: FAM_HFULL_ROT_F32,
        lang: Lang::Msl,
        header: HFULL_HELPERS.into(),
        body: include_str!("../msl/hfull_rot_f32.metal").into(),
        inputs: vec!["x"],
        outputs: vec!["y", "c_out"],
    }
}

pub fn t4_moe_prefill_gumid() -> KernelDef {
    const HELPER: &str = "\
template <int SUB_TM, int TN_V, int NSG_V, typename TB, typename MidT>
inline void hrnax_t4_gumid_tile(
    device half* x_raw,
    TB B,
    device MidT* mid_tile,
    const device half* s_exp,
    const device half* down_su_exp,
    const device float* c_tile,
    int n0,
    int n_dim,
    int k_dim,
    int rows_e,
    float gcap,
    float ucap) {
  using TA = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
  constexpr auto desc = matmul2d_descriptor(
      SUB_TM, TN_V, static_cast<int>(dynamic_extent), false, true, false,
      matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<NSG_V>> op;
  TA A(x_raw, dextents<int32_t, 2>(k_dim, rows_e));
  auto mB = B.slice(0, n0);
  auto acc = op.template get_destination_cooperative_tensor<TA, TB, float>();
  op.run(A, mB, acc);

  const uint inter = uint(n_dim >> 1);
  const uint j0 = uint(n0 >> 1);
  const uint16_t CAP = acc.get_capacity();
  #pragma unroll
  for (uint16_t i = 0; i < CAP; i += 2) {
    if (i + 1 < CAP && acc.is_valid_element(i) && acc.is_valid_element(i + 1)) {
      const auto idx0 = acc.get_multidimensional_index(i);
      const auto idx1 = acc.get_multidimensional_index(i + 1);
      const int ni0 = int(idx0[0]);
      const int mi0 = int(idx0[1]);
      if (mi0 < rows_e && (n0 + ni0 + 1) < n_dim
          && int(idx1[1]) == mi0 && int(idx1[0]) == ni0 + 1 && ((n0 + ni0) & 1) == 0) {
        const float cm = c_tile[mi0];
        const float gv = fma(float(s_exp[n0 + ni0]), acc[i] + cm, 0.0f);
        const float uv = fma(float(s_exp[n0 + ni0 + 1]), acc[i + 1] + cm, 0.0f);
        const uint j = j0 + uint(ni0 >> 1);
        const float act = hrnax_softcap_swiglu(gv, uv, gcap, ucap) * float(down_su_exp[j]);
        mid_tile[ulong(mi0) * ulong(inter) + ulong(j)] = MidT(act);
      }
    }
  }
}\n";
    KernelDef {
        name: FAM_T4_MOE_PREFILL_GUMID,
        lang: Lang::Msl,
        header: format!("{MPP_HEADER}\n{HFULL_HELPERS}\n{HELPER}"),
        body: include_str!("../msl/t4_moe_prefill_gumid.metal").into(),
        inputs: vec![
            "x_sorted", "c_sorted", "w", "s", "down_su", "tile_exp", "tile_off", "tile_len",
            "n_dim", "k_dim", "gate_cap", "up_cap",
        ],
        outputs: vec!["mid_out"],
    }
}

pub fn t8_prefill_nax() -> KernelDef {
    KernelDef {
        name: FAM_T8_PREFILL_NAX,
        lang: Lang::Msl,
        header: MPP_HEADER.into(),
        body: include_str!("../msl/t8_prefill_row_nax.metal").into(),
        inputs: vec!["x", "c", "w", "s", "m_dim", "n_dim", "k_dim"],
        outputs: vec!["out"],
    }
}

pub fn t8_prefill_nax_softcap() -> KernelDef {
    KernelDef {
        name: FAM_T8_PREFILL_NAX_SOFTCAP,
        lang: Lang::Msl,
        header: MPP_HEADER.into(),
        body: include_str!("../msl/t8_prefill_row_nax_softcap.metal").into(),
        inputs: vec!["x", "c", "w", "s", "m_dim", "n_dim", "k_dim", "cap"],
        outputs: vec!["out"],
    }
}

pub fn t4_prefill_nax() -> KernelDef {
    KernelDef {
        name: FAM_T4_PREFILL_NAX,
        lang: Lang::Msl,
        header: MPP_HEADER.into(),
        body: include_str!("../msl/t4_prefill_row_nax.metal").into(),
        inputs: vec!["x", "c", "w", "s", "m_dim", "n_dim", "k_dim"],
        outputs: vec!["out"],
    }
}

pub fn moe_bucket_plan() -> KernelDef {
    KernelDef {
        name: FAM_MOE_BUCKET_PLAN,
        lang: Lang::Msl,
        header: String::new(),
        body: include_str!("../msl/moe_bucket_plan.metal").into(),
        inputs: vec!["ids", "nslots", "topk", "experts"],
        outputs: vec!["b_exp", "b_cnt", "b_rows", "b_slots"],
    }
}

pub fn t4_moe_m1_row() -> KernelDef {
    KernelDef {
        name: FAM_T4_MOE_M1_ROW,
        lang: Lang::Msl,
        header: format!("{T4_ROW_HELPERS}\n{DL1_ROW_HELPERS}"),
        body: include_str!("../msl/t4_moe_m1_row.metal").into(),
        inputs: vec!["x", "c", "w", "s", "ids", "dl1_lut", "n_dim"],
        outputs: vec!["out"],
    }
}

pub fn t8_moe_m1_row() -> KernelDef {
    KernelDef {
        name: FAM_T8_MOE_M1_ROW,
        lang: Lang::Msl,
        header: T8_ROW_HELPERS.into(),
        body: include_str!("../msl/t8_moe_m1_row.metal").into(),
        inputs: vec!["x", "c", "w", "s", "ids", "n_dim"],
        outputs: vec!["out"],
    }
}

pub fn t4_moe_m1_down_reduce_conv() -> KernelDef {
    KernelDef {
        name: FAM_T4_MOE_M1_DOWN_CONV,
        lang: Lang::Msl,
        header: format!("{T4_ROW_HELPERS}\n{DL1_ROW_HELPERS}\n{STATIC_CONV_M1_HELPER}"),
        body: include_str!("../msl/t4_moe_m1_down_reduce_conv.metal").into(),
        inputs: vec![
            "x", "c", "w", "s", "ids", "weights", "tail", "conv_w", "resid", "dl1_lut", "n_dim",
            "topk", "conv_k", "conv_div",
        ],
        outputs: vec!["out", "pending"],
    }
}

pub fn t8_moe_m1_down_reduce_conv() -> KernelDef {
    KernelDef {
        name: FAM_T8_MOE_M1_DOWN_CONV,
        lang: Lang::Msl,
        header: format!("{T8_ROW_HELPERS}\n{STATIC_CONV_M1_HELPER}"),
        body: include_str!("../msl/t8_moe_m1_down_reduce_conv.metal").into(),
        inputs: vec![
            "x", "c", "w", "s", "ids", "weights", "tail", "conv_w", "resid", "n_dim", "topk",
            "conv_k", "conv_div",
        ],
        outputs: vec!["out", "pending"],
    }
}

pub fn moe_reduce_conv_resid() -> KernelDef {
    KernelDef {
        name: FAM_MOE_REDUCE_CONV_RESID,
        lang: Lang::Msl,
        header: String::new(),
        body: include_str!("../msl/moe_reduce_conv_resid.metal").into(),
        inputs: vec![
            "dn", "weights", "tail", "conv_w", "resid", "conv_src", "rows", "hidden", "topk",
            "conv_k", "conv_div",
        ],
        outputs: vec!["out", "pending"],
    }
}

/// Multi-slot fused MoE weighted reduce + static short_conv + residual add (up to 8 slices/launch).
/// Keeps total Metal buffers at `14` (`!any_stage && !any_tree`), `22` (one enabled), or `30` (both),
/// always safely within Metal's 31-buffer argument limit.
pub fn moe_reduce_conv_resid_multi(any_stage: bool, any_tree: bool) -> KernelDef {
    let mut inputs = vec![
        "dn", "weights", "conv_w", "resid", "meta", "tail0", "tail1", "tail2", "tail3", "tail4",
        "tail5", "tail6", "tail7",
    ];
    if any_tree {
        inputs.extend([
            "csrc0", "csrc1", "csrc2", "csrc3", "csrc4", "csrc5", "csrc6", "csrc7",
        ]);
    }
    let mut outputs = vec!["out"];
    if any_stage {
        outputs.extend([
            "pend0", "pend1", "pend2", "pend3", "pend4", "pend5", "pend6", "pend7",
        ]);
    }
    KernelDef {
        name: FAM_MOE_REDUCE_CONV_RESID_MULTI,
        lang: Lang::Msl,
        header: format!(
            "#define MOE_MULTI_ANY_STAGE {}\n#define MOE_MULTI_ANY_TREE {}\n",
            u32::from(any_stage),
            u32::from(any_tree)
        ),
        body: include_str!("../msl/moe_reduce_conv_resid_multi.metal").into(),
        inputs,
        outputs,
    }
}

pub fn t4_moe_bucket_row() -> KernelDef {
    KernelDef {
        name: FAM_T4_MOE_BUCKET_ROW,
        lang: Lang::Msl,
        header: format!("{T4_ROW_HELPERS}\n{DL1_ROW_HELPERS}"),
        body: include_str!("../msl/t4_moe_bucket_row.metal").into(),
        inputs: vec![
            "x", "c", "w", "s", "b_exp", "b_cnt", "b_in", "b_out", "dl1_lut", "n_dim",
        ],
        outputs: vec!["out"],
    }
}

pub fn t8_moe_bucket_row() -> KernelDef {
    KernelDef {
        name: FAM_T8_MOE_BUCKET_ROW,
        lang: Lang::Msl,
        header: T8_ROW_HELPERS.into(),
        body: include_str!("../msl/t8_moe_bucket_row.metal").into(),
        inputs: vec![
            "x", "c", "w", "s", "b_exp", "b_cnt", "b_in", "b_out", "n_dim",
        ],
        outputs: vec!["out"],
    }
}

pub fn moe_reduce() -> KernelDef {
    KernelDef {
        name: FAM_MOE_REDUCE,
        lang: Lang::Msl,
        header: MOE_REDUCE_HELPERS.into(),
        body: include_str!("../msl/moe_reduce.metal").into(),
        inputs: vec!["dn", "weights", "hidden", "topk"],
        outputs: vec!["out"],
    }
}

pub fn moe_tile_plan() -> KernelDef {
    KernelDef {
        name: FAM_MOE_TILE_PLAN,
        lang: Lang::Msl,
        header: String::new(),
        body: include_str!("../msl/moe_tile_plan.metal").into(),
        inputs: vec!["sids", "ord", "nslots", "experts", "max_tiles"],
        outputs: vec!["tile_exp", "tile_off", "tile_len", "inv_ord"],
    }
}

pub fn moe_gather_rot() -> KernelDef {
    KernelDef {
        name: FAM_MOE_GATHER_ROT,
        lang: Lang::Msl,
        header: String::new(),
        body: include_str!("../msl/moe_gather_rot.metal").into(),
        inputs: vec!["x_rot", "c", "ord", "k_dim", "topk"],
        outputs: vec!["x_sorted", "c_sorted"],
    }
}

pub fn t4_moe_prefill_nax() -> KernelDef {
    KernelDef {
        name: FAM_T4_MOE_PREFILL_NAX,
        lang: Lang::Msl,
        header: MOE_PREFILL_NAX_HELPER.into(),
        body: include_str!("../msl/t4_moe_prefill_row_nax.metal").into(),
        inputs: vec![
            "x_sorted", "c_sorted", "w", "s", "tile_exp", "tile_off", "tile_len", "n_dim", "k_dim",
        ],
        outputs: vec!["out_sorted"],
    }
}

pub fn t8_moe_prefill_nax() -> KernelDef {
    KernelDef {
        name: FAM_T8_MOE_PREFILL_NAX,
        lang: Lang::Msl,
        header: MOE_PREFILL_NAX_HELPER.into(),
        body: include_str!("../msl/t8_moe_prefill_row_nax.metal").into(),
        inputs: vec![
            "x_sorted", "c_sorted", "w", "s", "tile_exp", "tile_off", "tile_len", "n_dim", "k_dim",
        ],
        outputs: vec!["out_sorted"],
    }
}

pub fn t4_moe_sorted_simd() -> KernelDef {
    KernelDef {
        name: FAM_T4_MOE_SORTED_SIMD,
        lang: Lang::Msl,
        header: T4_ROW_HELPERS.into(),
        body: include_str!("../msl/t4_moe_sorted_simd.metal").into(),
        inputs: vec!["x_sorted", "c_sorted", "w", "s", "sids", "n_dim"],
        outputs: vec!["out_sorted"],
    }
}

pub fn t8_moe_sorted_simd() -> KernelDef {
    KernelDef {
        name: FAM_T8_MOE_SORTED_SIMD,
        lang: Lang::Msl,
        header: T8_ROW_HELPERS.into(),
        body: include_str!("../msl/t8_moe_sorted_simd.metal").into(),
        inputs: vec!["x_sorted", "c_sorted", "w", "s", "sids", "n_dim"],
        outputs: vec!["out_sorted"],
    }
}

pub fn moe_scatter_reduce() -> KernelDef {
    KernelDef {
        name: FAM_MOE_SCATTER_REDUCE,
        lang: Lang::Msl,
        header: MOE_REDUCE_HELPERS.into(),
        body: include_str!("../msl/moe_scatter_reduce.metal").into(),
        inputs: vec!["dn_sorted", "inv_ord", "weights", "hidden", "topk"],
        outputs: vec!["out"],
    }
}

pub fn moe_hot_plan() -> KernelDef {
    KernelDef {
        name: FAM_MOE_HOT_PLAN,
        lang: Lang::Msl,
        header: String::new(),
        body: include_str!("../msl/moe_hot_plan.metal").into(),
        inputs: vec!["b_cnt", "nslots", "max_hot"],
        outputs: vec!["hot_bi", "hot_off", "hot_cnt"],
    }
}

pub fn moe_hot_gather() -> KernelDef {
    KernelDef {
        name: FAM_MOE_HOT_GATHER,
        lang: Lang::Msl,
        header: MOE_REDUCE_HELPERS.into(),
        body: include_str!("../msl/moe_hot_gather.metal").into(),
        inputs: vec![
            "x", "c", "b_in", "hot_bi", "hot_off", "hot_cnt", "k_dim", "nslots",
        ],
        outputs: vec!["x_hot", "c_hot"],
    }
}

pub fn t4_moe_bucket_nax() -> KernelDef {
    KernelDef {
        name: FAM_T4_MOE_BUCKET_NAX,
        lang: Lang::Msl,
        header: MOE_PREFILL_NAX_HELPER.into(),
        body: include_str!("../msl/t4_moe_bucket_nax.metal").into(),
        inputs: vec![
            "x_hot", "c_hot", "w", "s", "b_exp", "b_out", "hot_bi", "hot_off", "hot_cnt", "n_dim",
            "k_dim",
        ],
        outputs: vec!["out"],
    }
}

pub fn t8_moe_bucket_nax() -> KernelDef {
    KernelDef {
        name: FAM_T8_MOE_BUCKET_NAX,
        lang: Lang::Msl,
        header: MOE_PREFILL_NAX_HELPER.into(),
        body: include_str!("../msl/t8_moe_bucket_nax.metal").into(),
        inputs: vec![
            "x_hot", "c_hot", "w", "s", "b_exp", "b_out", "hot_bi", "hot_off", "hot_cnt", "n_dim",
            "k_dim",
        ],
        outputs: vec!["out"],
    }
}

// ------------------------------------------------------------------ Gate N0 (Plan N)

const N0_NATIVE_HELPERS: &str = include_str!("../msl/n0_native_helpers.metal");
const N0_PREFILL_HELPERS: &str = include_str!("../msl/n0_prefill_helpers.metal");
const N0_BF16_HELPERS: &str = include_str!("../msl/n0_bf16_helpers.metal");

pub const FAM_N0_NV_M1_ROW: &str = "hrnax_n0_nvfp4_m1_row";
pub const FAM_N0_MX_M1_ROW: &str = "hrnax_n0_mxfp8_m1_row";
pub const FAM_N0_NV_BUCKET_ROW: &str = "hrnax_n0_nvfp4_bucket_row";
pub const FAM_N0_MX_BUCKET_ROW: &str = "hrnax_n0_mxfp8_bucket_row";
pub const FAM_N0_NV_BUCKET_NAX: &str = "hrnax_n0_nvfp4_bucket_nax";
pub const FAM_N0_MX_BUCKET_NAX: &str = "hrnax_n0_mxfp8_bucket_nax";
pub const FAM_N0_NV_PREFILL_TG: &str = "hrnax_n0_nvfp4_prefill_tg";
pub const FAM_N0_MX_PREFILL_TG: &str = "hrnax_n0_mxfp8_prefill_tg";
pub const FAM_N0_NV_PREFILL_GUMID: &str = "hrnax_n0_nvfp4_prefill_gumid";
pub const FAM_N0_MX_PREFILL_GUMID: &str = "hrnax_n0_mxfp8_prefill_gumid";
pub const FAM_N0_COPY_PREFILL_TG: &str = "hrnax_n0_copy_prefill_tg";
pub const FAM_N0_NV_PROBE: &str = "hrnax_n0_nvfp4_probe";
pub const FAM_N0_MX_PROBE: &str = "hrnax_n0_mxfp8_probe";
pub const FAM_N0_BF16_DECODE_ROW: &str = "hrnax_n0_bf16_decode_row";
pub const FAM_N0_BF16_PREFILL_NAX: &str = "hrnax_n0_bf16_prefill_nax";

// ------------------------------------------------------------------ hrnax-v6 (T6 + SplitT8T6T4)

pub const FAM_T6_DECODE_ROW: &str = "hrnax_t6_decode_row";
pub const FAM_T6_PREFILL_NAX: &str = "hrnax_t6_prefill_row_nax";
pub const FAM_SPLIT_MOE_M1_ROW: &str = "hrnax_split_t8_t6_t4_moe_m1_row";
pub const FAM_SPLIT_MOE_BUCKET_ROW: &str = "hrnax_split_t8_t6_t4_moe_bucket_row";
pub const FAM_SPLIT_MOE_PREFILL_NAX: &str = "hrnax_split_t8_t6_t4_moe_prefill_nax";
pub const FAM_SPLIT_MOE_PREFILL_GUMID: &str = "hrnax_split_t8_t6_t4_moe_prefill_gumid";
pub const FAM_SPLIT_MOE_SORTED_SIMD: &str = "hrnax_split_t8_t6_t4_moe_sorted_simd";

// ------------------------------------------------------------------ M5 Metal 4.1 INT8-act & Indirect
pub const FAM_ROT_F16_TO_I8: &str = "hrnax_rot_f16_to_i8";
pub const FAM_ROT_F16_TO_I8_BLK: &str = "hrnax_rot_f16_to_i8_blk";
pub const FAM_MOE_GATHER_ROT_I8: &str = "hrnax_moe_gather_rot_i8";
pub const FAM_HFULL_ROT_TO_I8: &str = "hrnax_hfull_rot_to_i8";
pub const FAM_SPLIT_MOE_PREFILL_I8_BLK_GUMID: &str =
    "hrnax_split_t8_t6_t4_moe_prefill_i8_blk_gumid";
pub const FAM_SPLIT_MOE_PREFILL_I8_BLK_NAX: &str = "hrnax_split_t8_t6_t4_moe_prefill_i8_blk_nax";
pub const FAM_T4_PREFILL_I8_NAX: &str = "hrnax_t4_prefill_i8_nax";
pub const FAM_T8_PREFILL_I8_NAX: &str = "hrnax_t8_prefill_i8_nax";
pub const FAM_T6_PREFILL_I8_NAX: &str = "hrnax_t6_prefill_i8_nax";
pub const FAM_SPLIT_MOE_PREFILL_I8_NAX: &str = "hrnax_split_t8_t6_t4_moe_prefill_i8_nax";
pub const FAM_DL1_DEQUANT_I8: &str = "dl1_dequant_i8";
pub const FAM_T4_MOE_PREFILL_I8_NAX: &str = "hrnax_t4_moe_prefill_i8_nax";
pub const FAM_T8_MOE_PREFILL_I8_NAX: &str = "hrnax_t8_moe_prefill_i8_nax";
pub const FAM_MOE_BUCKET_PLAN_IND: &str = "hrnax_moe_bucket_plan_ind";
pub const FAM_MOE_TILE_PLAN_IND: &str = "hrnax_moe_tile_plan_ind";

fn n0_native_header(fmt: u32) -> String {
    format!("#define N0_FMT {fmt}\n{N0_NATIVE_HELPERS}")
}

fn n0_prefill_header(fmt: u32) -> String {
    format!(
        "{MPP_HEADER}#define N0_FMT {fmt}\n{HFULL_HELPERS}\n{N0_NATIVE_HELPERS}\n{N0_PREFILL_HELPERS}"
    )
}

/// NVFP4 M=1 gathered expert decode (templates `K_DIM`, `IN_IS_SLOT`, `HI`).
pub fn n0_nv_m1_row() -> KernelDef {
    KernelDef {
        name: FAM_N0_NV_M1_ROW,
        lang: Lang::Msl,
        header: n0_native_header(1),
        body: include_str!("../msl/n0_moe_m1_row.metal").into(),
        inputs: vec!["x", "w", "sc", "g", "ids", "n_dim"],
        outputs: vec!["out"],
    }
}

/// MXFP8 M=1 gathered expert decode (templates `K_DIM`, `IN_IS_SLOT`, `HI`).
pub fn n0_mx_m1_row() -> KernelDef {
    KernelDef {
        name: FAM_N0_MX_M1_ROW,
        lang: Lang::Msl,
        header: n0_native_header(2),
        body: include_str!("../msl/n0_moe_m1_row.metal").into(),
        inputs: vec!["x", "w", "sc", "ids", "n_dim"],
        outputs: vec!["out"],
    }
}

/// NVFP4 bucketed expert decode/verify (templates `K_DIM`, `MAX_CNT`, `HI`).
pub fn n0_nv_bucket_row() -> KernelDef {
    KernelDef {
        name: FAM_N0_NV_BUCKET_ROW,
        lang: Lang::Msl,
        header: n0_native_header(1),
        body: include_str!("../msl/n0_moe_bucket_row.metal").into(),
        inputs: vec![
            "x", "w", "sc", "g", "b_exp", "b_cnt", "b_in", "b_out", "n_dim",
        ],
        outputs: vec!["out"],
    }
}

/// MXFP8 bucketed expert decode/verify (templates `K_DIM`, `MAX_CNT`, `HI`, `NAX_MIN_CNT`).
pub fn n0_mx_bucket_row() -> KernelDef {
    KernelDef {
        name: FAM_N0_MX_BUCKET_ROW,
        lang: Lang::Msl,
        header: n0_native_header(2),
        body: include_str!("../msl/n0_moe_bucket_row.metal").into(),
        inputs: vec!["x", "w", "sc", "b_exp", "b_cnt", "b_in", "b_out", "n_dim"],
        outputs: vec!["out"],
    }
}

/// NVFP4 hot-bucket NAX decode (templates `CAP`, `TW`, `TN`, `TK`, `NSG`, `DB`, `SEG`, `TINY`, `PASSES`).
pub fn n0_nv_bucket_nax() -> KernelDef {
    KernelDef {
        name: FAM_N0_NV_BUCKET_NAX,
        lang: Lang::Msl,
        header: n0_prefill_header(1),
        body: include_str!("../msl/n0_moe_bucket_nax.metal").into(),
        inputs: vec![
            "x_hot", "w", "sc", "g", "b_exp", "b_out", "hot_bi", "hot_off", "hot_cnt", "n_dim",
            "k_dim", "nslots",
        ],
        outputs: vec!["out"],
    }
}

/// MXFP8 hot-bucket NAX decode (templates `CAP`, `TW`, `TN`, `TK`, `NSG`, `DB`, `SEG`, `TINY`, `PASSES`).
pub fn n0_mx_bucket_nax() -> KernelDef {
    KernelDef {
        name: FAM_N0_MX_BUCKET_NAX,
        lang: Lang::Msl,
        header: n0_prefill_header(2),
        body: include_str!("../msl/n0_moe_bucket_nax.metal").into(),
        inputs: vec![
            "x_hot", "w", "sc", "rexp", "b_exp", "b_out", "hot_bi", "hot_off", "hot_cnt", "n_dim",
            "k_dim", "nslots",
        ],
        outputs: vec!["out"],
    }
}

/// NVFP4 sorted prefill, threadgroup decode + matmul2d (templates `TW`, `TM`, `TN`, `TK`, `NSG`, `DIRECT`, `DB`, `SEG`, `TINY`, `PASSES`).
pub fn n0_nv_prefill_tg() -> KernelDef {
    KernelDef {
        name: FAM_N0_NV_PREFILL_TG,
        lang: Lang::Msl,
        header: n0_prefill_header(1),
        body: include_str!("../msl/n0_moe_prefill_tg.metal").into(),
        inputs: vec![
            "x_sorted", "w", "sc", "g", "tile_exp", "tile_off", "tile_len", "n_dim", "k_dim",
            "nslots",
        ],
        outputs: vec!["out_sorted"],
    }
}

/// MXFP8 sorted prefill, threadgroup decode + matmul2d (templates as NVFP4).
pub fn n0_mx_prefill_tg() -> KernelDef {
    KernelDef {
        name: FAM_N0_MX_PREFILL_TG,
        lang: Lang::Msl,
        header: n0_prefill_header(2),
        body: include_str!("../msl/n0_moe_prefill_tg.metal").into(),
        inputs: vec![
            "x_sorted", "w", "sc", "rexp", "tile_exp", "tile_off", "tile_len", "n_dim", "k_dim",
            "nslots",
        ],
        outputs: vec!["out_sorted"],
    }
}

/// NVFP4 register-fused sorted prefill `gate_up` + soft-capped SwiGLU + multi-plane split -> `mid_out`.
pub fn n0_nv_prefill_gumid() -> KernelDef {
    KernelDef {
        name: FAM_N0_NV_PREFILL_GUMID,
        lang: Lang::Msl,
        header: n0_prefill_header(1),
        body: include_str!("../msl/n0_moe_prefill_gumid.metal").into(),
        inputs: vec![
            "x_sorted", "w", "sc", "g", "tile_exp", "tile_off", "tile_len", "n_dim", "k_dim",
            "nslots", "gcap", "ucap",
        ],
        outputs: vec!["mid_out"],
    }
}

/// MXFP8 register-fused sorted prefill `gate_up` + soft-capped SwiGLU + multi-plane split -> `mid_out`.
pub fn n0_mx_prefill_gumid() -> KernelDef {
    KernelDef {
        name: FAM_N0_MX_PREFILL_GUMID,
        lang: Lang::Msl,
        header: n0_prefill_header(2),
        body: include_str!("../msl/n0_moe_prefill_gumid.metal").into(),
        inputs: vec![
            "x_sorted", "w", "sc", "rexp", "tile_exp", "tile_off", "tile_len", "n_dim", "k_dim",
            "nslots", "gcap", "ucap",
        ],
        outputs: vec!["mid_out"],
    }
}

/// Ceiling: plain TW weights copied to threadgroup memory (or read directly, `DIRECT`) + matmul2d.
pub fn n0_copy_prefill_tg() -> KernelDef {
    KernelDef {
        name: FAM_N0_COPY_PREFILL_TG,
        lang: Lang::Msl,
        header: n0_prefill_header(0),
        body: include_str!("../msl/n0_moe_prefill_tg.metal").into(),
        inputs: vec![
            "x_sorted", "w", "tile_exp", "tile_off", "tile_len", "n_dim", "k_dim", "nslots",
        ],
        outputs: vec!["out_sorted"],
    }
}

/// NVFP4 weight probe (dot-path FP32 values and half / bfloat tile values).
pub fn n0_nv_probe() -> KernelDef {
    KernelDef {
        name: FAM_N0_NV_PROBE,
        lang: Lang::Msl,
        header: n0_native_header(1),
        body: include_str!("../msl/n0_decode_probe.metal").into(),
        inputs: vec!["w", "sc", "rexp", "n_dim", "k_dim"],
        outputs: vec!["dot", "th", "tb"],
    }
}

/// MXFP8 weight probe.
pub fn n0_mx_probe() -> KernelDef {
    KernelDef {
        name: FAM_N0_MX_PROBE,
        lang: Lang::Msl,
        header: n0_native_header(2),
        body: include_str!("../msl/n0_decode_probe.metal").into(),
        inputs: vec!["w", "sc", "rexp", "n_dim", "k_dim"],
        outputs: vec!["dot", "th", "tb"],
    }
}

pub const FAM_N0_MID_SOFTCAP: &str = "hrnax_n0_mid_softcap";
pub const FAM_N0_GATHER_X: &str = "hrnax_n0_gather_x";

/// Native-expert mid activation: soft-capped SwiGLU, unrotated (templates `OutT`, `PASSES`).
pub fn n0_mid_softcap() -> KernelDef {
    KernelDef {
        name: FAM_N0_MID_SOFTCAP,
        lang: Lang::Msl,
        header: format!("{HFULL_HELPERS}\n{MOE_REDUCE_HELPERS}"),
        body: include_str!("../msl/n0_mid_softcap.metal").into(),
        inputs: vec!["gu", "inter", "slots", "gate_cap", "up_cap"],
        outputs: vec!["mid"],
    }
}

/// Native-expert prefill gather of the input (F16 or F32) into sorted slot order, optionally split
/// into `PASSES` planes (templates `XT`, `OutT`, `PASSES`).
pub fn n0_gather_x() -> KernelDef {
    KernelDef {
        name: FAM_N0_GATHER_X,
        lang: Lang::Msl,
        header: format!("{HFULL_HELPERS}\n{MOE_REDUCE_HELPERS}"),
        body: include_str!("../msl/n0_gather_x.metal").into(),
        inputs: vec!["x", "ord", "k_dim", "topk", "nslots"],
        outputs: vec!["x_sorted"],
    }
}

/// Dense BF16 decode/verify row kernel (templates `K_DIM`, `ROWS`, `XT`, `OutT`).
pub fn n0_bf16_decode_row() -> KernelDef {
    KernelDef {
        name: FAM_N0_BF16_DECODE_ROW,
        lang: Lang::Msl,
        header: N0_BF16_HELPERS.into(),
        body: include_str!("../msl/n0_bf16_decode_row.metal").into(),
        inputs: vec!["x", "w", "m_dim", "n_dim"],
        outputs: vec!["out"],
    }
}

/// Dense BF16 prefill `matmul2d(bfloat, bfloat)` (templates `TM`, `TN`, `NSG`, `OutT`).
pub fn n0_bf16_prefill_nax() -> KernelDef {
    KernelDef {
        name: FAM_N0_BF16_PREFILL_NAX,
        lang: Lang::Msl,
        header: MPP_HEADER.into(),
        body: include_str!("../msl/n0_bf16_prefill_nax.metal").into(),
        inputs: vec!["x", "w", "m_dim", "n_dim", "k_dim"],
        outputs: vec!["out"],
    }
}

/// Dense `T6` (`4*q_hi(i4) + q_lo(u2)`) decode/verify row kernel (templates `K_DIM`, `ROWS`, `OutT`).
pub fn t6_decode_row() -> KernelDef {
    KernelDef {
        name: FAM_T6_DECODE_ROW,
        lang: Lang::Msl,
        header: T6_ROW_HELPERS.into(),
        body: include_str!("../msl/t6_decode_row.metal").into(),
        inputs: vec!["x", "c", "w_hi", "w_lo", "s", "m_dim", "n_dim"],
        outputs: vec!["out"],
    }
}

/// Dense `T6` Metal 4 NAX prefill kernel with double-buffered TG `int8_t` staging
/// (templates `TM`, `TN`, `NSG`, `OutT`).
pub fn t6_prefill_nax() -> KernelDef {
    KernelDef {
        name: FAM_T6_PREFILL_NAX,
        lang: Lang::Msl,
        header: T6_NAX_HELPERS.into(),
        body: include_str!("../msl/t6_prefill_row_nax.metal").into(),
        inputs: vec!["x", "c", "w_hi", "w_lo", "s", "m_dim", "n_dim", "k_dim"],
        outputs: vec!["out"],
    }
}

/// Zero-divergence contiguous `SplitT8T6T4` `M=1` routed MoE decode kernel
/// (templates `K_DIM`, `IN_IS_SLOT`, `T4_CODEC`, `T3_CODEC`).
pub fn split_moe_m1_row() -> KernelDef {
    KernelDef {
        name: FAM_SPLIT_MOE_M1_ROW,
        lang: Lang::Msl,
        header: format!("{T6_ROW_HELPERS}\n{DL1_ROW_HELPERS}"),
        body: include_str!("../msl/split_t8_t6_t4_moe_m1_row.metal").into(),
        inputs: vec![
            "x",
            "c",
            "w_t8",
            "w_t6_hi",
            "w_t6_lo",
            "w_t4",
            "w_t3",
            "dl1_lut",
            "dl1_lut_t3",
            "s",
            "ids",
            "n_dim",
            "n8",
            "n6",
            "n4",
        ],
        outputs: vec!["out"],
    }
}

/// Zero-divergence contiguous `SplitT8T6T4` bucketed routed MoE decode/verify kernel
/// (templates `K_DIM`, `MAX_CNT`, `T4_CODEC`, `T3_CODEC`).
pub fn split_moe_bucket_row() -> KernelDef {
    KernelDef {
        name: FAM_SPLIT_MOE_BUCKET_ROW,
        lang: Lang::Msl,
        header: format!("{T6_ROW_HELPERS}\n{DL1_ROW_HELPERS}"),
        body: include_str!("../msl/split_t8_t6_t4_moe_bucket_row.metal").into(),
        inputs: vec![
            "x",
            "c",
            "w_t8",
            "w_t6_hi",
            "w_t6_lo",
            "w_t4",
            "w_t3",
            "dl1_lut",
            "dl1_lut_t3",
            "s",
            "b_exp",
            "b_cnt",
            "b_in",
            "b_out",
            "n_dim",
            "n8",
            "n6",
            "n4",
        ],
        outputs: vec!["out"],
    }
}

/// Zero-divergence contiguous `SplitT8T6T4` routed MoE Metal 4 NAX prefill kernel
/// (templates `TM`, `TN`, `NSG`, `T4_CODEC`, `T3_CODEC`, `OutT`).
pub fn split_moe_prefill_nax() -> KernelDef {
    KernelDef {
        name: FAM_SPLIT_MOE_PREFILL_NAX,
        lang: Lang::Msl,
        header: format!("{T6_NAX_HELPERS}\n{DL1_NAX_HELPERS}"),
        body: include_str!("../msl/split_t8_t6_t4_moe_prefill_nax.metal").into(),
        inputs: vec![
            "x_sorted",
            "c_sorted",
            "w_t8",
            "w_t6_hi",
            "w_t6_lo",
            "w_t4",
            "w_t3",
            "dl1_lut",
            "dl1_lut_t3",
            "s",
            "tile_exp",
            "tile_off",
            "tile_len",
            "n_dim",
            "k_dim",
            "n8",
            "n6",
            "n4",
        ],
        outputs: vec!["out_sorted"],
    }
}

/// Zero-divergence contiguous `SplitT8T6T4` register-fused `gate_up + softcap_swiglu * down_su -> mid_out`
/// Metal 4 NAX prefill kernel supporting all tiers (`T8`, `T6`, `T4`, and `Direct-L1` `dl1_4b/3b/2b`)
/// (templates `TM`, `TN`, `NSG`, `T4_CODEC`, `T3_CODEC`, `MidT`).
pub fn split_moe_prefill_gumid() -> KernelDef {
    const HELPERS: &str = r#"
template <bool HAS_CM, typename AccT, typename MidT>
inline void hrnax_split_gumid_epilogue(
    thread AccT& acc,
    device MidT* mid_tile,
    const device half* s_exp,
    const device half* down_su_exp,
    const device float* c_tile,
    int n0,
    int n_dim,
    int rows_e,
    float gcap,
    float ucap) {
  const uint inter = uint(n_dim >> 1);
  const uint j0 = uint(n0 >> 1);
  const uint16_t CAP = acc.get_capacity();
  #pragma unroll
  for (uint16_t i = 0; i < CAP; i += 2) {
    if (i + 1 < CAP && acc.is_valid_element(i) && acc.is_valid_element(i + 1)) {
      const auto idx0 = acc.get_multidimensional_index(i);
      const auto idx1 = acc.get_multidimensional_index(i + 1);
      const int ni0 = int(idx0[0]);
      const int mi0 = int(idx0[1]);
      if (mi0 < rows_e && (n0 + ni0 + 1) < n_dim
          && int(idx1[1]) == mi0 && int(idx1[0]) == ni0 + 1 && ((n0 + ni0) & 1) == 0) {
        const float cm = HAS_CM ? c_tile[mi0] : 0.0f;
        const float gv = fma(float(s_exp[n0 + ni0]), acc[i] + cm, 0.0f);
        const float uv = fma(float(s_exp[n0 + ni0 + 1]), acc[i + 1] + cm, 0.0f);
        const uint j = j0 + uint(ni0 >> 1);
        float sw = hrnax_softcap_swiglu(gv, uv, gcap, ucap);
        if constexpr (metal::is_same_v<MidT, half>) {
          sw = clamp(sw, -65504.0f, 65504.0f);
        }
        float act = sw * float(down_su_exp[j]);
        if constexpr (metal::is_same_v<MidT, half>) {
          act = clamp(act, -65504.0f, 65504.0f);
        }
        mid_tile[ulong(mi0) * ulong(inter) + ulong(j)] = MidT(act);
      }
    }
  }
}

template <int SUB_TM, int TN, int NSG, typename TB, typename MidT>
inline void hrnax_split_direct_gumid_tile(
    device half* x_raw,
    TB B,
    device MidT* mid_tile,
    const device half* s_exp,
    const device half* down_su_exp,
    const device float* c_tile,
    int n0,
    int n_dim,
    int k_dim,
    int rows_e,
    float gcap,
    float ucap) {
  using TA = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
  constexpr auto desc = matmul2d_descriptor(
      SUB_TM, TN, static_cast<int>(dynamic_extent), false, true, false,
      matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  TA A(x_raw, dextents<int32_t, 2>(k_dim, rows_e));
  auto mB = B.slice(0, n0);
  auto acc = op.template get_destination_cooperative_tensor<TA, TB, float>();
  op.run(A, mB, acc);
  hrnax_split_gumid_epilogue<true>(acc, mid_tile, s_exp, down_su_exp, c_tile, n0, n_dim, rows_e, gcap, ucap);
}

template <int SUB_TM, int TN, int TK, int NSG, typename MidT>
inline void hrnax_t6_gumid_tile(
    device half* x_raw,
    const device uint8_t* w_hi,
    const device uint8_t* w_lo,
    device MidT* mid_tile,
    const device half* s_exp,
    const device half* down_su_exp,
    const device float* c_tile,
    int n0,
    int rows_e,
    int n_dim,
    int k_dim,
    float gcap,
    float ucap,
    threadgroup int8_t* wt,
    uint tid) {
  using TA = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
  using TBt = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>;
  constexpr auto desc = matmul2d_descriptor(
      SUB_TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  TA A(x_raw, dextents<int32_t, 2>(k_dim, rows_e));
  auto acc = op.template get_destination_cooperative_tensor<TA, TBt, float>();
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }
  const int chunks = k_dim / TK;
  hrnax_t6_stage_chunk<TN, TK, NSG * 32>(w_hi, w_lo, n0, n_dim, k_dim, 0, wt, tid);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int ch = 0; ch < chunks; ++ch) {
    if (ch + 1 < chunks) {
      hrnax_t6_stage_chunk<TN, TK, NSG * 32>(
          w_hi, w_lo, n0, n_dim, k_dim, ch + 1, wt + ((ch + 1) & 1) * TN * TK, tid);
    }
    TBt B(wt + (ch & 1) * TN * TK, dextents<int32_t, 2>(TK, TN));
    auto mA = A.slice(ch * TK, 0);
    op.run(mA, B, acc);
    if (ch + 1 < chunks) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  hrnax_split_gumid_epilogue<true>(acc, mid_tile, s_exp, down_su_exp, c_tile, n0, n_dim, rows_e, gcap, ucap);
}

template <int SUB_TM, int TN, int TK, int NSG, int CODEC, typename MidT>
inline void hrnax_dl1_gumid_tile(
    device half* x_raw,
    const device uint8_t* w_exp,
    const device uint8_t* dl1_lut,
    device MidT* mid_tile,
    const device half* s_exp,
    const device half* down_su_exp,
    int n0,
    int rows_e,
    int n_dim,
    int k_dim,
    float gcap,
    float ucap,
    threadgroup int8_t* wt,
    uint tid) {
  using TA = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
  using TBt = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>;
  constexpr auto desc = matmul2d_descriptor(
      SUB_TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  TA A(x_raw, dextents<int32_t, 2>(k_dim, rows_e));
  auto acc = op.template get_destination_cooperative_tensor<TA, TBt, float>();
  #pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }
  const ulong row_bytes = hrnax_dl1_nax_row_bytes(CODEC, uint(k_dim));
  const int chunks = k_dim / TK;
  hrnax_dl1_stage_chunk<TN, TK, NSG * 32, CODEC>(
      w_exp, dl1_lut, n0, n_dim, row_bytes, 0, wt, tid);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int ch = 0; ch < chunks; ++ch) {
    if (ch + 1 < chunks) {
      hrnax_dl1_stage_chunk<TN, TK, NSG * 32, CODEC>(
          w_exp, dl1_lut, n0, n_dim, row_bytes, ch + 1, wt + ((ch + 1) & 1) * TN * TK, tid);
    }
    TBt B(wt + (ch & 1) * TN * TK, dextents<int32_t, 2>(TK, TN));
    auto mA = A.slice(ch * TK, 0);
    op.run(mA, B, acc);
    if (ch + 1 < chunks) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  hrnax_split_gumid_epilogue<false>(acc, mid_tile, s_exp, down_su_exp, nullptr, n0, n_dim, rows_e, gcap, ucap);
}
"#;
    KernelDef {
        name: FAM_SPLIT_MOE_PREFILL_GUMID,
        lang: Lang::Msl,
        header: format!("{HFULL_HELPERS}\n{T6_NAX_HELPERS}\n{DL1_NAX_HELPERS}\n{HELPERS}"),
        body: include_str!("../msl/split_t8_t6_t4_moe_prefill_gumid.metal").into(),
        inputs: vec![
            "x_sorted",
            "c_sorted",
            "w_t8",
            "w_t6_hi",
            "w_t6_lo",
            "w_t4",
            "w_t3",
            "dl1_lut",
            "dl1_lut_t3",
            "s",
            "down_su",
            "tile_exp",
            "tile_off",
            "tile_len",
            "n_dim",
            "k_dim",
            "n8",
            "n6",
            "n4",
            "gate_cap",
            "up_cap",
        ],
        outputs: vec!["mid_out"],
    }
}

/// Coalesced 8-sublane `simd_shuffle` Direct-L1 decode-once `int8_t` unpacker (`[n_rows, k_dim]`).
pub fn dl1_dequant_i8() -> KernelDef {
    KernelDef {
        name: FAM_DL1_DEQUANT_I8,
        lang: Lang::Msl,
        header: String::new(),
        body: include_str!("../msl/dl1_dequant_i8.metal").into(),
        inputs: vec!["w", "dl1_lut", "n_rows", "k_dim"],
        outputs: vec!["out_i8"],
    }
}

/// Zero-divergence contiguous `SplitT8T6T4` routed MoE SIMD prefill fallback (`HwClass::Simd`)
/// (templates `K_DIM`, `T4_CODEC`, `T3_CODEC`).
pub fn split_moe_sorted_simd() -> KernelDef {
    KernelDef {
        name: FAM_SPLIT_MOE_SORTED_SIMD,
        lang: Lang::Msl,
        header: format!("{T6_ROW_HELPERS}\n{DL1_ROW_HELPERS}"),
        body: include_str!("../msl/split_t8_t6_t4_moe_sorted_simd.metal").into(),
        inputs: vec![
            "x_sorted",
            "c_sorted",
            "w_t8",
            "w_t6_hi",
            "w_t6_lo",
            "w_t4",
            "w_t3",
            "dl1_lut",
            "dl1_lut_t3",
            "s",
            "tile_exp",
            "tile_off",
            "tile_len",
            "n_dim",
            "n8",
            "n6",
            "n4",
        ],
        outputs: vec!["out_sorted"],
    }
}

/// Per-token symmetric INT8 activation quantizer over pre-rotated F16 `x_rot` (template `EMIT_U8`).
pub fn rot_f16_to_i8() -> KernelDef {
    KernelDef {
        name: FAM_ROT_F16_TO_I8,
        lang: Lang::Msl,
        header: String::new(),
        body: include_str!("../msl/rot_f16_to_i8.metal").into(),
        inputs: vec!["x", "m_dim", "k_dim"],
        outputs: vec!["x_i8", "x_u8", "sx"],
    }
}

/// Dense `T4` double-narrow INT8-activation NAX prefill (`int8_t x int4b_format -> int32_t`).
pub fn t4_prefill_i8_nax() -> KernelDef {
    KernelDef {
        name: FAM_T4_PREFILL_I8_NAX,
        lang: Lang::Msl,
        header: format!("#define I8_TIER 4\n{MPP_HEADER}"),
        body: include_str!("../msl/dense_prefill_i8_nax.metal").into(),
        inputs: vec!["x_i8", "sx", "c", "w", "s", "m_dim", "n_dim", "k_dim"],
        outputs: vec!["out"],
    }
}

/// Dense `T8` double-narrow INT8-activation NAX prefill (`int8_t x int8_t -> int32_t`).
pub fn t8_prefill_i8_nax() -> KernelDef {
    KernelDef {
        name: FAM_T8_PREFILL_I8_NAX,
        lang: Lang::Msl,
        header: format!("#define I8_TIER 8\n{MPP_HEADER}"),
        body: include_str!("../msl/dense_prefill_i8_nax.metal").into(),
        inputs: vec!["x_i8", "sx", "c", "w", "s", "m_dim", "n_dim", "k_dim"],
        outputs: vec!["out"],
    }
}

/// Dense `T6` algebraic INT8-activation NAX prefill (`4*(i8 x i4) + (u8 x u2) - 128*u2_sum`).
pub fn t6_prefill_i8_nax() -> KernelDef {
    KernelDef {
        name: FAM_T6_PREFILL_I8_NAX,
        lang: Lang::Msl,
        header: MOE_I8_NAX_HELPERS.into(),
        body: include_str!("../msl/t6_prefill_i8_nax.metal").into(),
        inputs: vec![
            "x_i8", "x_u8", "sx", "c", "w_hi", "w_lo", "s", "m_dim", "n_dim", "k_dim",
        ],
        outputs: vec!["out"],
    }
}

/// Contiguous `SplitT8T6T4` routed MoE double-narrow INT8-activation Metal 4 NAX prefill.
pub fn split_moe_prefill_i8_nax() -> KernelDef {
    KernelDef {
        name: FAM_SPLIT_MOE_PREFILL_I8_NAX,
        lang: Lang::Msl,
        header: format!("{MOE_I8_NAX_HELPERS}\n{DL1_NAX_HELPERS}"),
        body: include_str!("../msl/split_t8_t6_t4_moe_prefill_i8_nax.metal").into(),
        inputs: vec![
            "x_i8",
            "x_u8",
            "sx_sorted",
            "c_sorted",
            "w_t8",
            "w_t6_hi",
            "w_t6_lo",
            "w_t4",
            "w_t3",
            "dl1_lut",
            "dl1_lut_t3",
            "s",
            "tile_exp",
            "tile_off",
            "tile_len",
            "n_dim",
            "k_dim",
            "n8",
            "n6",
            "n4",
        ],
        outputs: vec!["out_sorted"],
    }
}

/// Uniform `T4` / `Dl1_4b` routed MoE double-narrow INT8-activation Metal 4 NAX prefill.
pub fn t4_moe_prefill_i8_nax() -> KernelDef {
    KernelDef {
        name: FAM_T4_MOE_PREFILL_I8_NAX,
        lang: Lang::Msl,
        header: format!("#define I8_TIER 4\n{MOE_I8_NAX_HELPERS}\n{DL1_NAX_HELPERS}"),
        body: include_str!("../msl/moe_prefill_i8_nax.metal").into(),
        inputs: vec![
            "x_i8",
            "sx_sorted",
            "c_sorted",
            "w",
            "s",
            "tile_exp",
            "tile_off",
            "tile_len",
            "dl1_lut",
            "n_dim",
            "k_dim",
        ],
        outputs: vec!["out_sorted"],
    }
}

/// Uniform `T8` routed MoE double-narrow INT8-activation Metal 4 NAX prefill.
pub fn t8_moe_prefill_i8_nax() -> KernelDef {
    KernelDef {
        name: FAM_T8_MOE_PREFILL_I8_NAX,
        lang: Lang::Msl,
        header: format!("#define I8_TIER 8\n{MOE_I8_NAX_HELPERS}\n{DL1_NAX_HELPERS}"),
        body: include_str!("../msl/moe_prefill_i8_nax.metal").into(),
        inputs: vec![
            "x_i8",
            "sx_sorted",
            "c_sorted",
            "w",
            "s",
            "tile_exp",
            "tile_off",
            "tile_len",
            "dl1_lut",
            "n_dim",
            "k_dim",
        ],
        outputs: vec!["out_sorted"],
    }
}

/// GPU bucket planner emitting 2 indirect threadgroup dispatch triples `[n_tiles_gu, active, 1]`
/// and `[n_tiles_dn, active, 1]` into `ind_args` (`U32[6]`).
pub fn moe_bucket_plan_ind() -> KernelDef {
    KernelDef {
        name: FAM_MOE_BUCKET_PLAN_IND,
        lang: Lang::Msl,
        header: "#define EMIT_INDIRECT 1\n".into(),
        body: include_str!("../msl/moe_bucket_plan.metal").into(),
        inputs: vec![
            "ids",
            "nslots",
            "topk",
            "experts",
            "n_tiles_gu",
            "n_tiles_dn",
        ],
        outputs: vec!["b_exp", "b_cnt", "b_rows", "b_slots", "ind_args"],
    }
}

/// GPU tile planner emitting 2 indirect threadgroup dispatch triples `[active_tiles, n_tiles_gu, 1]`
/// and `[active_tiles, n_tiles_dn, 1]` into `ind_args` (`U32[6]`).
pub fn moe_tile_plan_ind() -> KernelDef {
    KernelDef {
        name: FAM_MOE_TILE_PLAN_IND,
        lang: Lang::Msl,
        header: "#define EMIT_INDIRECT 1\n".into(),
        body: include_str!("../msl/moe_tile_plan.metal").into(),
        inputs: vec![
            "sids",
            "ord",
            "nslots",
            "experts",
            "max_tiles",
            "n_tiles_gu",
            "n_tiles_dn",
        ],
        outputs: vec!["tile_exp", "tile_off", "tile_len", "inv_ord", "ind_args"],
    }
}

/// Tier-2 block-scaled symmetric INT8 activation quantizer over pre-rotated F16 `x_rot`
/// (template `BLK_K` = `0`, `128`, or `256`).
pub fn rot_f16_to_i8_blk() -> KernelDef {
    KernelDef {
        name: FAM_ROT_F16_TO_I8_BLK,
        lang: Lang::Msl,
        header: String::new(),
        body: include_str!("../msl/rot_f16_to_i8_blk.metal").into(),
        inputs: vec!["x", "m_dim", "k_dim"],
        outputs: vec!["x_i8", "sx"],
    }
}

/// 16B-vectorized gather of pre-quantized `(x_i8_tok, sx_tok, c)` into sorted slot order.
pub fn moe_gather_rot_i8() -> KernelDef {
    KernelDef {
        name: FAM_MOE_GATHER_ROT_I8,
        lang: Lang::Msl,
        header: String::new(),
        body: include_str!("../msl/moe_gather_rot_i8.metal").into(),
        inputs: vec![
            "x_i8_tok", "sx_tok", "c", "ord", "k_dim", "topk", "n_blocks", "nslots",
        ],
        outputs: vec!["x_i8_sorted", "sx_sorted", "c_sorted"],
    }
}

/// Fused 2-stage full-row Hadamard rotation + block-scaled symmetric INT8 quantization
/// (templates `K_DIM`, `NUM_SGS`, `BLK_K`, `InT`).
pub fn hfull_rot_to_i8() -> KernelDef {
    KernelDef {
        name: FAM_HFULL_ROT_TO_I8,
        lang: Lang::Msl,
        header: HFULL_HELPERS.into(),
        body: include_str!("../msl/hfull_rot_to_i8.metal").into(),
        inputs: vec!["x"],
        outputs: vec!["y_i8", "sx_out", "c_out"],
    }
}

/// Tier-2 block-scaled INT8-activation register-fused `SplitT8T6T4` `gate_up + softcap_swiglu * down_su`
/// Metal 4.1 NAX prefill kernel (`<= 16 KiB` TG SRAM, supports `T8`/`T6`/`T4` and all 9 `Direct-L1` codecs).
pub fn split_moe_prefill_i8_blk_gumid() -> KernelDef {
    KernelDef {
        name: FAM_SPLIT_MOE_PREFILL_I8_BLK_GUMID,
        lang: Lang::Msl,
        header: format!(
            "{HFULL_HELPERS}\n{T6_NAX_HELPERS}\n{DL1_NAX_HELPERS}\n{MOE_I8_BLK_NAX_HELPERS}"
        ),
        body: include_str!("../msl/split_t8_t6_t4_moe_prefill_i8_blk_gumid.metal").into(),
        inputs: vec![
            "x_i8",
            "sx_sorted",
            "c_sorted",
            "w_t8",
            "w_t6_hi",
            "w_t6_lo",
            "w_t4",
            "w_t3",
            "dl1_lut",
            "dl1_lut_t3",
            "s",
            "down_su",
            "tile_exp",
            "tile_off",
            "tile_len",
            "n_dim",
            "k_dim",
            "n8",
            "n6",
            "n4",
            "gate_cap",
            "up_cap",
            "nslots",
        ],
        outputs: vec!["mid_out"],
    }
}

/// Tier-2 block-scaled INT8-activation `SplitT8T6T4` routed MoE Metal 4.1 NAX projection kernel
/// (`OutT` = `float16_t` or `float`, `<= 16 KiB` TG SRAM, supports `T8`/`T6`/`T4` and all 9 `Direct-L1` codecs).
pub fn split_moe_prefill_i8_blk_nax() -> KernelDef {
    KernelDef {
        name: FAM_SPLIT_MOE_PREFILL_I8_BLK_NAX,
        lang: Lang::Msl,
        header: format!(
            "{HFULL_HELPERS}\n{T6_NAX_HELPERS}\n{DL1_NAX_HELPERS}\n{MOE_I8_BLK_NAX_HELPERS}"
        ),
        body: include_str!("../msl/split_t8_t6_t4_moe_prefill_i8_blk_nax.metal").into(),
        inputs: vec![
            "x_i8",
            "sx_sorted",
            "c_sorted",
            "w_t8",
            "w_t6_hi",
            "w_t6_lo",
            "w_t4",
            "w_t3",
            "dl1_lut",
            "dl1_lut_t3",
            "s",
            "tile_exp",
            "tile_off",
            "tile_len",
            "n_dim",
            "k_dim",
            "n8",
            "n6",
            "n4",
            "nslots",
        ],
        outputs: vec!["out_sorted"],
    }
}
