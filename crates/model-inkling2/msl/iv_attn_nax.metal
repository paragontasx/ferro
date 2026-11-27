// iv_attn_nax: written for hivengine. Apple M5 NAX matrix-unit bidirectional
// attention over all n rows of one image, no score matrix. 4 simdgroups (128 threads) = 64 query rows per threadgroup
// (16 rows/SG) sharing cooperatively staged 32-key K and V tiles in 8.5 KiB TG memory. Uses bfloat hi+lo split
// (A_hi*B_hi + A_hi*B_lo + A_lo*B_hi -> 16-bit mantissa, <1e-5 rel_rms vs FP64 twin) on native BF16 matmul2d(16,32,16).
// Fixed 32-key blocks preserve tiles_change_no_byte bit-exact.
#pragma clang fp contract(off)
constexpr uint TT = 32u;
constexpr uint STRIDE = uint(HD) + 4u;
constexpr uint DBLOCKS = uint(HD) / 32u;
constexpr uint KBLOCKS = uint(HD) / 16u;

const uint tid = thread_position_in_threadgroup.x;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint row0 = (threadgroup_position_in_grid.x * 4u + sg) * 16u;
const uint hh = threadgroup_position_in_grid.y;
const uint H = uint(heads);
const uint N = uint(n);
const uint R = uint(rows);

const short qid = short(lane >> 2u);
const uint fn = uint(((qid & 2) | short(lane & 1u)) * 4);
const uint fm = uint((qid & 4) | short((lane >> 1u) & 3u));

const uint r0 = row0 + fm;
const uint r1 = row0 + fm + 8u;
const bool r0_ok = r0 < R;
const bool r1_ok = r1 < R;

const device float* qp0 = qv + (size_t(r0_ok ? r0 : 0u) * H + hh) * uint(HD) + fn;
const device float* qp1 = qv + (size_t(r1_ok ? r1 : 0u) * H + hh) * uint(HD) + fn;

vec<bfloat, 4> q0_hi[KBLOCKS], q0_lo[KBLOCKS];
vec<bfloat, 4> q1_hi[KBLOCKS], q1_lo[KBLOCKS];
#pragma unroll
for (uint kb = 0u; kb < KBLOCKS; ++kb) {
  const float4 v0 = r0_ok ? (*(const device float4*)(qp0 + kb * 16u)) * scale : float4(0.0f);
  const float4 v1 = r1_ok ? (*(const device float4*)(qp1 + kb * 16u)) * scale : float4(0.0f);
  q0_hi[kb] = vec<bfloat, 4>(v0);
  q0_lo[kb] = vec<bfloat, 4>(v0 - float4(q0_hi[kb]));
  q1_hi[kb] = vec<bfloat, 4>(v1);
  q1_lo[kb] = vec<bfloat, 4>(v1 - float4(q1_hi[kb]));
}

constexpr auto desc_qk = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_qk, execution_simdgroup> op_qk;
constexpr auto desc_pv = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc_pv, execution_simdgroup> op_pv;

auto pva_hi = op_pv.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
auto pva_lo = op_pv.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
auto pvb_hi = op_pv.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto pvb_lo = op_pv.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
auto o0 = op_pv.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pva_hi)>,
                                                   metal::remove_addrspace_t<decltype(pvb_hi)>, float>();
auto o1 = op_pv.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(pva_hi)>,
                                                   metal::remove_addrspace_t<decltype(pvb_hi)>, float>();
for (short i = 0; i < 16; ++i) {
  o0[i] = 0.0f;
  o1[i] = 0.0f;
}

threadgroup bfloat smem_hi[TT * STRIDE];
threadgroup bfloat smem_lo[TT * STRIDE];
float m0 = -INFINITY, m1 = -INFINITY;
float l0 = 0.0f, l1 = 0.0f;

constexpr uint HD4 = uint(HD) / 4u;
constexpr uint TOTAL4 = TT * HD4;

for (uint base = 0u; base < N; base += TT) {
  const uint cnt = min(TT, N - base);
  // 1. Cooperatively stage 32 keys of K (hi + lo bfloat) into smem.
  for (uint e = tid; e < TOTAL4; e += 128u) {
    const uint j = e / HD4;
    const uint d4 = (e - j * HD4) * 4u;
    float4 kv4 = float4(0.0f);
    if (j < cnt) {
      kv4 = *(const device float4*)(kv + (size_t(base + j) * H + hh) * uint(HD) + d4);
    }
    const vec<bfloat, 4> khi = vec<bfloat, 4>(kv4);
    const vec<bfloat, 4> klo = vec<bfloat, 4>(kv4 - float4(khi));
    *(threadgroup vec<bfloat, 4>*)(smem_hi + j * STRIDE + d4) = khi;
    *(threadgroup vec<bfloat, 4>*)(smem_lo + j * STRIDE + d4) = klo;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 2. S = Q * K^T (16 x 32) via hi+lo BF16 NAX matmul2d.
  auto qka_hi = op_qk.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto qka_lo = op_qk.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto qkb_hi = op_qk.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto qkb_lo = op_qk.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto s_cc = op_qk.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(qka_hi)>,
                                                       metal::remove_addrspace_t<decltype(qkb_hi)>, float>();
  for (short i = 0; i < 16; ++i) s_cc[i] = 0.0f;

  #pragma unroll
  for (uint kb = 0u; kb < KBLOCKS; ++kb) {
    const uint ks = kb * 16u;
    const vec<bfloat, 4> kha = *(const threadgroup vec<bfloat, 4>*)(smem_hi + fm * STRIDE + ks + fn);
    const vec<bfloat, 4> khb = *(const threadgroup vec<bfloat, 4>*)(smem_hi + (fm + 8u) * STRIDE + ks + fn);
    const vec<bfloat, 4> khc = *(const threadgroup vec<bfloat, 4>*)(smem_hi + (16u + fm) * STRIDE + ks + fn);
    const vec<bfloat, 4> khd = *(const threadgroup vec<bfloat, 4>*)(smem_hi + (24u + fm) * STRIDE + ks + fn);
    const vec<bfloat, 4> kla = *(const threadgroup vec<bfloat, 4>*)(smem_lo + fm * STRIDE + ks + fn);
    const vec<bfloat, 4> klb = *(const threadgroup vec<bfloat, 4>*)(smem_lo + (fm + 8u) * STRIDE + ks + fn);
    const vec<bfloat, 4> klc = *(const threadgroup vec<bfloat, 4>*)(smem_lo + (16u + fm) * STRIDE + ks + fn);
    const vec<bfloat, 4> kld = *(const threadgroup vec<bfloat, 4>*)(smem_lo + (24u + fm) * STRIDE + ks + fn);
    for (short j = 0; j < 4; ++j) {
      qka_hi[j] = q0_hi[kb][j];
      qka_hi[4 + j] = q1_hi[kb][j];
      qka_lo[j] = q0_lo[kb][j];
      qka_lo[4 + j] = q1_lo[kb][j];
      qkb_hi[j] = kha[j];
      qkb_hi[4 + j] = khb[j];
      qkb_hi[8 + j] = khc[j];
      qkb_hi[12 + j] = khd[j];
      qkb_lo[j] = kla[j];
      qkb_lo[4 + j] = klb[j];
      qkb_lo[8 + j] = klc[j];
      qkb_lo[12 + j] = kld[j];
    }
    op_qk.run(qka_hi, qkb_hi, s_cc);
    op_qk.run(qka_hi, qkb_lo, s_cc);
    op_qk.run(qka_lo, qkb_hi, s_cc);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 3. Cooperatively stage 32 values of V (hi + lo bfloat) into smem.
  for (uint e = tid; e < TOTAL4; e += 128u) {
    const uint j = e / HD4;
    const uint d4 = (e - j * HD4) * 4u;
    float4 vv4 = float4(0.0f);
    if (j < cnt) {
      vv4 = *(const device float4*)(vv + (size_t(base + j) * H + hh) * uint(HD) + d4);
    }
    const vec<bfloat, 4> vhi = vec<bfloat, 4>(vv4);
    const vec<bfloat, 4> vlo = vec<bfloat, 4>(vv4 - float4(vhi));
    *(threadgroup vec<bfloat, 4>*)(smem_hi + j * STRIDE + d4) = vhi;
    *(threadgroup vec<bfloat, 4>*)(smem_lo + j * STRIDE + d4) = vlo;
  }

  // 4. Register-only online softmax over the 32 keys for rows r0 and r1.
  float mx0 = -INFINITY, mx1 = -INFINITY;
  for (uint j = 0u; j < 4u; ++j) {
    const bool ok_lo = (fn + j) < cnt;
    const bool ok_hi = (16u + fn + j) < cnt;
    const float s0_lo = ok_lo ? float(s_cc[j]) : -INFINITY;
    const float s0_hi = ok_hi ? float(s_cc[8u + j]) : -INFINITY;
    const float s1_lo = ok_lo ? float(s_cc[4u + j]) : -INFINITY;
    const float s1_hi = ok_hi ? float(s_cc[12u + j]) : -INFINITY;
    s_cc[j] = s0_lo;
    s_cc[8u + j] = s0_hi;
    s_cc[4u + j] = s1_lo;
    s_cc[12u + j] = s1_hi;
    mx0 = max(mx0, max(s0_lo, s0_hi));
    mx1 = max(mx1, max(s1_lo, s1_hi));
  }
  mx0 = max(mx0, simd_shuffle_xor(mx0, 1u));
  mx0 = max(mx0, simd_shuffle_xor(mx0, 8u));
  mx1 = max(mx1, simd_shuffle_xor(mx1, 1u));
  mx1 = max(mx1, simd_shuffle_xor(mx1, 8u));

  if (mx0 > m0) {
    const float al = metal::exp(m0 - mx0);
    l0 *= al;
    for (short j = 0; j < 4; ++j) {
      o0[j] *= al;
      o0[8 + j] *= al;
      o1[j] *= al;
      o1[8 + j] *= al;
    }
    m0 = mx0;
  }
  if (mx1 > m1) {
    const float al = metal::exp(m1 - mx1);
    l1 *= al;
    for (short j = 0; j < 4; ++j) {
      o0[4 + j] *= al;
      o0[12 + j] *= al;
      o1[4 + j] *= al;
      o1[12 + j] *= al;
    }
    m1 = mx1;
  }

  float sum0 = 0.0f, sum1 = 0.0f;
  for (uint j = 0u; j < 4u; ++j) {
    const bool ok_lo = (fn + j) < cnt;
    const bool ok_hi = (16u + fn + j) < cnt;
    const float p0_lo = ok_lo ? metal::exp(float(s_cc[j]) - m0) : 0.0f;
    const float p0_hi = ok_hi ? metal::exp(float(s_cc[8u + j]) - m0) : 0.0f;
    const float p1_lo = ok_lo ? metal::exp(float(s_cc[4u + j]) - m1) : 0.0f;
    const float p1_hi = ok_hi ? metal::exp(float(s_cc[12u + j]) - m1) : 0.0f;
    s_cc[j] = p0_lo;
    s_cc[8u + j] = p0_hi;
    s_cc[4u + j] = p1_lo;
    s_cc[12u + j] = p1_hi;
    sum0 += p0_lo + p0_hi;
    sum1 += p1_lo + p1_hi;
  }
  sum0 += simd_shuffle_xor(sum0, 1u);
  sum0 += simd_shuffle_xor(sum0, 8u);
  sum1 += simd_shuffle_xor(sum1, 1u);
  sum1 += simd_shuffle_xor(sum1, 8u);
  l0 += sum0;
  l1 += sum1;

  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 5. O += P * V (16 x 64 = two 16 x 32 tiles) via hi+lo BF16 NAX matmul2d.
  for (uint kh = 0u; kh < 2u; ++kh) {
    const uint k0 = kh * 16u;
    const uint poff = kh * 8u;
    for (short j = 0; j < 4; ++j) {
      const float a0 = float(s_cc[poff + j]);
      const float a1 = float(s_cc[poff + 4 + j]);
      const bfloat h0 = bfloat(a0);
      const bfloat h1 = bfloat(a1);
      pva_hi[j] = h0;
      pva_hi[4 + j] = h1;
      pva_lo[j] = bfloat(a0 - float(h0));
      pva_lo[4 + j] = bfloat(a1 - float(h1));
    }
    // D-block 0: columns 0..31
    {
      const vec<bfloat, 4> vha = *(const threadgroup vec<bfloat, 4>*)(smem_hi + (k0 + fm) * STRIDE + fn);
      const vec<bfloat, 4> vhb = *(const threadgroup vec<bfloat, 4>*)(smem_hi + (k0 + fm + 8u) * STRIDE + fn);
      const vec<bfloat, 4> vhc = *(const threadgroup vec<bfloat, 4>*)(smem_hi + (k0 + fm) * STRIDE + 16u + fn);
      const vec<bfloat, 4> vhd = *(const threadgroup vec<bfloat, 4>*)(smem_hi + (k0 + fm + 8u) * STRIDE + 16u + fn);
      const vec<bfloat, 4> vla = *(const threadgroup vec<bfloat, 4>*)(smem_lo + (k0 + fm) * STRIDE + fn);
      const vec<bfloat, 4> vlb = *(const threadgroup vec<bfloat, 4>*)(smem_lo + (k0 + fm + 8u) * STRIDE + fn);
      const vec<bfloat, 4> vlc = *(const threadgroup vec<bfloat, 4>*)(smem_lo + (k0 + fm) * STRIDE + 16u + fn);
      const vec<bfloat, 4> vld = *(const threadgroup vec<bfloat, 4>*)(smem_lo + (k0 + fm + 8u) * STRIDE + 16u + fn);
      for (short j = 0; j < 4; ++j) {
        pvb_hi[j] = vha[j];
        pvb_hi[4 + j] = vhb[j];
        pvb_hi[8 + j] = vhc[j];
        pvb_hi[12 + j] = vhd[j];
        pvb_lo[j] = vla[j];
        pvb_lo[4 + j] = vlb[j];
        pvb_lo[8 + j] = vlc[j];
        pvb_lo[12 + j] = vld[j];
      }
      op_pv.run(pva_hi, pvb_hi, o0);
      op_pv.run(pva_hi, pvb_lo, o0);
      op_pv.run(pva_lo, pvb_hi, o0);
    }
    // D-block 1: columns 32..63 (when HD == 64)
    if (DBLOCKS > 1u) {
      const vec<bfloat, 4> vha = *(const threadgroup vec<bfloat, 4>*)(smem_hi + (k0 + fm) * STRIDE + 32u + fn);
      const vec<bfloat, 4> vhb = *(const threadgroup vec<bfloat, 4>*)(smem_hi + (k0 + fm + 8u) * STRIDE + 32u + fn);
      const vec<bfloat, 4> vhc = *(const threadgroup vec<bfloat, 4>*)(smem_hi + (k0 + fm) * STRIDE + 48u + fn);
      const vec<bfloat, 4> vhd = *(const threadgroup vec<bfloat, 4>*)(smem_hi + (k0 + fm + 8u) * STRIDE + 48u + fn);
      const vec<bfloat, 4> vla = *(const threadgroup vec<bfloat, 4>*)(smem_lo + (k0 + fm) * STRIDE + 32u + fn);
      const vec<bfloat, 4> vlb = *(const threadgroup vec<bfloat, 4>*)(smem_lo + (k0 + fm + 8u) * STRIDE + 32u + fn);
      const vec<bfloat, 4> vlc = *(const threadgroup vec<bfloat, 4>*)(smem_lo + (k0 + fm) * STRIDE + 48u + fn);
      const vec<bfloat, 4> vld = *(const threadgroup vec<bfloat, 4>*)(smem_lo + (k0 + fm + 8u) * STRIDE + 48u + fn);
      for (short j = 0; j < 4; ++j) {
        pvb_hi[j] = vha[j];
        pvb_hi[4 + j] = vhb[j];
        pvb_hi[8 + j] = vhc[j];
        pvb_hi[12 + j] = vhd[j];
        pvb_lo[j] = vla[j];
        pvb_lo[4 + j] = vlb[j];
        pvb_lo[8 + j] = vlc[j];
        pvb_lo[12 + j] = vld[j];
      }
      op_pv.run(pva_hi, pvb_hi, o1);
      op_pv.run(pva_hi, pvb_lo, o1);
      op_pv.run(pva_lo, pvb_hi, o1);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

if (r0_ok) {
  const float inv0 = 1.0f / l0;
  device float* op = out + (size_t(r0) * H + hh) * uint(HD) + fn;
  *(device float4*)(op) = float4(o0[0], o0[1], o0[2], o0[3]) * inv0;
  *(device float4*)(op + 16u) = float4(o0[8], o0[9], o0[10], o0[11]) * inv0;
  if (DBLOCKS > 1u) {
    *(device float4*)(op + 32u) = float4(o1[0], o1[1], o1[2], o1[3]) * inv0;
    *(device float4*)(op + 48u) = float4(o1[8], o1[9], o1[10], o1[11]) * inv0;
  }
}
if (r1_ok) {
  const float inv1 = 1.0f / l1;
  device float* op = out + (size_t(r1) * H + hh) * uint(HD) + fn;
  *(device float4*)(op) = float4(o0[4], o0[5], o0[6], o0[7]) * inv1;
  *(device float4*)(op + 16u) = float4(o0[12], o0[13], o0[14], o0[15]) * inv1;
  if (DBLOCKS > 1u) {
    *(device float4*)(op + 32u) = float4(o1[4], o1[5], o1[6], o1[7]) * inv1;
    *(device float4*)(op + 48u) = float4(o1[12], o1[13], o1[14], o1[15]) * inv1;
  }
}
