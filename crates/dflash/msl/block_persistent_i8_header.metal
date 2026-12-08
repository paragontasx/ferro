// Clean-room helpers for the macOS 27 1-launch persistent 5-layer DFlash2 INT8 megakernel.
// Low-register TO=2 design (~48 regs/thread -> 0 spills, high occupancy across 80-120 TGs on M5 Max)
// with fused conv2tap(side=1, +resid)+rms_norm and fused gate+up+SiLU.
// Every op matches the discrete GPU kernels with identical rounding points (`#pragma clang fp contract(off)`).
#pragma clang fp contract(off)

struct DflashLayerPtrs {
  uint64_t input_norm;   // bfloat16_t[hidden]
  uint64_t post_norm;    // bfloat16_t[hidden]
  uint64_t q_w;          // int8_t[q_width * hidden]
  uint64_t q_s;          // half[q_width]
  uint64_t k_w;          // int8_t[kv_width * hidden]
  uint64_t k_s;          // half[kv_width]
  uint64_t v_w;          // int8_t[kv_width * hidden]
  uint64_t v_s;          // half[kv_width]
  uint64_t o_w;          // int8_t[hidden * q_width]
  uint64_t o_s;          // half[hidden]
  uint64_t q_norm;       // bfloat16_t[128]
  uint64_t k_norm;       // bfloat16_t[128]
  uint64_t gate_w;       // int8_t[inter * hidden]
  uint64_t gate_s;       // half[inter]
  uint64_t up_w;         // int8_t[inter * hidden]
  uint64_t up_s;         // half[inter]
  uint64_t down_w;       // int8_t[hidden * inter]
  uint64_t down_s;       // half[hidden]
  uint64_t attn_base;    // bfloat16_t[4 * hidden]
  uint64_t attn_proj_w;  // int8_t[crows * hidden]
  uint64_t attn_proj_s;  // half[crows]
  uint64_t mlp_base;     // bfloat16_t[4 * hidden]
  uint64_t mlp_proj_w;   // int8_t[crows * hidden]
  uint64_t mlp_proj_s;   // half[crows]
  uint64_t ring_k;       // bfloat16_t[ring_cap * kv_width]
  uint64_t ring_v;       // bfloat16_t[ring_cap * kv_width]
};

struct DflashPersistDesc {
  uint64_t final_norm;   // bfloat16_t[hidden]
  uint64_t anchor;
  uint64_t ring_pos;
  uint32_t num_layers;
  uint32_t rows;
  uint32_t out_rows;
  uint32_t ring_len;
  uint32_t ring_phys;
  uint32_t ring_cap;
  uint32_t window;
  uint32_t nch;
  uint32_t n_tgs;
  uint32_t hidden;
  uint32_t inter;
  uint32_t heads;
  uint32_t kv_heads;
  uint32_t crows;
  uint32_t conv_group;
  float    rms_eps;
  float    attn_scale;
  uint32_t chunk;
  DflashLayerPtrs layers[8];
};

inline void dp_grid_barrier(
    device coherent(device) atomic_uint* sync,
    thread uint& sense,
    uint tid,
    uint n_tgs) {
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  if (tid == 0u) {
    const uint next_s = sense ^ 1u;
    const uint prev =
        atomic_fetch_add_explicit(&sync[0], 1u, memory_order_acq_rel, mem_flags::mem_device);
    if (prev + 1u == n_tgs) {
      atomic_store_explicit(&sync[0], 0u, memory_order_relaxed, mem_flags::mem_device);
      atomic_store_explicit(&sync[1], next_s, memory_order_release, mem_flags::mem_device);
    } else {
      while (atomic_load_explicit(&sync[1], memory_order_acquire, mem_flags::mem_device) !=
             next_s) {
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  sense ^= 1u;
}

template <typename SrcPtr, typename DstPtr>
inline void dp_rms_norm_row(
    SrcPtr x,
    const device bfloat16_t* w,
    DstPtr out,
    uint row,
    uint d,
    float eps,
    uint tid,
    uint sg,
    uint lane,
    threadgroup float* partial) {
  const size_t base = size_t(row) * d;
  float acc = 0.0f;
  for (uint i = tid; i < d; i += 256u) {
    const float v = float(x[base + i]);
    acc += v * v;
  }
  acc = simd_sum(acc);
  if (lane == 0u) {
    partial[sg] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0u; s < 8u; ++s) {
    total += partial[s];
  }
  const float inv = metal::precise::rsqrt(total / float(d) + eps);
  for (uint i = tid; i < d; i += 256u) {
    const float n = float(x[base + i]) * inv;
    out[base + i] = bfloat16_t(float(w[i]) * float(bfloat16_t(n)));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Fused 0-ULP conv2tap(side=1, +res -> hres_out) + rms_norm(hres_out, norm_w -> norm_out)
// for one row inside one 256-thread TG (eliminates 1 grid barrier + 1 DRAM pass per call).
template <typename NormDstPtr>
inline void dp_conv2tap_resid_rms_row(
    const device bfloat16_t* x,
    const device bfloat16_t* delta,
    const device bfloat16_t* base,
    const device bfloat16_t* res,
    const device bfloat16_t* norm_w,
    device coherent(device) bfloat16_t* hres_c,
    const device bfloat16_t* hres_r,
    NormDstPtr norm_out,
    uint row,
    uint hid,
    uint conv_group,
    float eps,
    uint tid,
    uint sg,
    uint lane,
    threadgroup float* partial) {
  const uint groups = hid / conv_group;
  const uint per_row = 4u * groups;
  const size_t rbase = size_t(row) * hid;
  float acc = 0.0f;
  for (uint ch = tid; ch < hid; ch += 256u) {
    const uint g = ch / conv_group;
    const float c0 = float(bfloat16_t(
        float(base[2u * hid + ch]) + float(delta[row * per_row + 2u * groups + g])));
    float o = float(bfloat16_t(c0 * float(x[rbase + ch])));
    if (row >= 1u) {
      const float c1 = float(bfloat16_t(
          float(base[3u * hid + ch]) + float(delta[row * per_row + 3u * groups + g])));
      const float p = float(bfloat16_t(c1 * float(x[size_t(row - 1u) * hid + ch])));
      o = float(bfloat16_t(o + p));
    }
    const bfloat16_t hr = bfloat16_t(float(res[rbase + ch]) + o);
    hres_c[rbase + ch] = hr;
    const float v = float(hr);
    acc += v * v;
  }
  acc = simd_sum(acc);
  if (lane == 0u) {
    partial[sg] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint s = 0u; s < 8u; ++s) {
    total += partial[s];
  }
  const float inv = metal::precise::rsqrt(total / float(hid) + eps);
  for (uint ch = tid; ch < hid; ch += 256u) {
    const float n = float(hres_c[rbase + ch]) * inv;
    norm_out[rbase + ch] = bfloat16_t(float(norm_w[ch]) * float(bfloat16_t(n)));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Low-register TO=2 INT8 GEMM tile (16 acc regs + 8 weight regs -> <= 48 regs/thread, 0 spills).
template <int TR>
inline void dp_matmul_i8_tile2(
    uint64_t w_addr,
    uint64_t s_addr,
    const device bfloat16_t* x,
    device coherent(device) bfloat16_t* y,
    uint in_dim,
    uint out_dim,
    uint o0,
    uint nr,
    uint lane) {
  const uint in4 = in_dim >> 2u;
  const device char4* w4 = reinterpret_cast<const device char4*>(w_addr);
  const device half* s = reinterpret_cast<const device half*>(s_addr);
  const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(x);

  const uint oi0 = o0;
  const uint oi1 = min(o0 + 1u, out_dim - 1u);
  const size_t wb0 = size_t(oi0) * in4;
  const size_t wb1 = size_t(oi1) * in4;
  const float sc0 = float(s[oi0]);
  const float sc1 = float(s[oi1]);

  for (uint r0 = 0u; r0 < nr; r0 += uint(TR)) {
    float acc0[TR], acc1[TR];
#pragma unroll
    for (uint r = 0u; r < uint(TR); ++r) {
      acc0[r] = 0.0f;
      acc1[r] = 0.0f;
    }

    if (r0 + uint(TR) <= nr) {
      const device bfloat4* xr0 = x4 + size_t(r0) * in4;
      for (uint k = lane; k < in4; k += 32u) {
        const float4 wv0 = float4(w4[wb0 + k]);
        const float4 wv1 = float4(w4[wb1 + k]);
#pragma unroll
        for (uint r = 0u; r < uint(TR); ++r) {
          const float4 xv = float4(xr0[r * in4 + k]);
          acc0[r] = fma(xv.x, wv0.x, fma(xv.y, wv0.y, fma(xv.z, wv0.z, fma(xv.w, wv0.w, acc0[r]))));
          acc1[r] = fma(xv.x, wv1.x, fma(xv.y, wv1.y, fma(xv.z, wv1.z, fma(xv.w, wv1.w, acc1[r]))));
        }
      }
    } else {
      for (uint k = lane; k < in4; k += 32u) {
        const float4 wv0 = float4(w4[wb0 + k]);
        const float4 wv1 = float4(w4[wb1 + k]);
#pragma unroll
        for (uint r = 0u; r < uint(TR); ++r) {
          const uint rr = min(r0 + r, nr - 1u);
          const float4 xv = float4(x4[rr * in4 + k]);
          acc0[r] = fma(xv.x, wv0.x, fma(xv.y, wv0.y, fma(xv.z, wv0.z, fma(xv.w, wv0.w, acc0[r]))));
          acc1[r] = fma(xv.x, wv1.x, fma(xv.y, wv1.y, fma(xv.z, wv1.z, fma(xv.w, wv1.w, acc1[r]))));
        }
      }
    }

#pragma unroll
    for (uint r = 0u; r < uint(TR); ++r) {
      const float s0 = simd_sum(acc0[r]);
      const float s1 = simd_sum(acc1[r]);
      if (r0 + r < nr) {
        const size_t yb = size_t(r0 + r) * out_dim + o0;
        if (lane == 0u) y[yb + 0u] = bfloat16_t(s0 * sc0);
        if (lane == 1u && o0 + 1u < out_dim) y[yb + 1u] = bfloat16_t(s1 * sc1);
      }
    }
  }
}

// Ultra-low-register fused 1-channel gate + up + exact ds_silu_mul (16 acc regs + 8 weight regs,
// matching dp_matmul_i8_tile2's register budget so AGX can allocate 24-32 SGs/core across 120-160 TGs!).
template <int TR>
inline void dp_gate_up_silu_i8_tile1(
    uint64_t wg_addr,
    uint64_t sg_addr,
    uint64_t wu_addr,
    uint64_t su_addr,
    const device bfloat16_t* x,
    const device bfloat16_t* sig_table,
    device coherent(device) bfloat16_t* mid,
    uint in_dim,
    uint out_dim,
    uint oi,
    uint nr,
    uint lane) {
  const uint in4 = in_dim >> 2u;
  const device char4* wg4 = reinterpret_cast<const device char4*>(wg_addr);
  const device half* sg = reinterpret_cast<const device half*>(sg_addr);
  const device char4* wu4 = reinterpret_cast<const device char4*>(wu_addr);
  const device half* su = reinterpret_cast<const device half*>(su_addr);
  const device bfloat4* x4 = reinterpret_cast<const device bfloat4*>(x);

  const size_t wb = size_t(oi) * in4;
  const float sc_g = float(sg[oi]);
  const float sc_u = float(su[oi]);

  for (uint r0 = 0u; r0 < nr; r0 += uint(TR)) {
    float g0[TR], u0[TR];
#pragma unroll
    for (uint r = 0u; r < uint(TR); ++r) {
      g0[r] = 0.0f;
      u0[r] = 0.0f;
    }

    if (r0 + uint(TR) <= nr) {
      const device bfloat4* xr0 = x4 + size_t(r0) * in4;
      for (uint k = lane; k < in4; k += 32u) {
        const float4 wvg = float4(wg4[wb + k]);
        const float4 wvu = float4(wu4[wb + k]);
#pragma unroll
        for (uint r = 0u; r < uint(TR); ++r) {
          const float4 xv = float4(xr0[r * in4 + k]);
          g0[r] = fma(xv.x, wvg.x, fma(xv.y, wvg.y, fma(xv.z, wvg.z, fma(xv.w, wvg.w, g0[r]))));
          u0[r] = fma(xv.x, wvu.x, fma(xv.y, wvu.y, fma(xv.z, wvu.z, fma(xv.w, wvu.w, u0[r]))));
        }
      }
    } else {
      for (uint k = lane; k < in4; k += 32u) {
        const float4 wvg = float4(wg4[wb + k]);
        const float4 wvu = float4(wu4[wb + k]);
#pragma unroll
        for (uint r = 0u; r < uint(TR); ++r) {
          const uint rr = min(r0 + r, nr - 1u);
          const float4 xv = float4(x4[rr * in4 + k]);
          g0[r] = fma(xv.x, wvg.x, fma(xv.y, wvg.y, fma(xv.z, wvg.z, fma(xv.w, wvg.w, g0[r]))));
          u0[r] = fma(xv.x, wvu.x, fma(xv.y, wvu.y, fma(xv.z, wvu.z, fma(xv.w, wvu.w, u0[r]))));
        }
      }
    }

#pragma unroll
    for (uint r = 0u; r < uint(TR); ++r) {
      const float sg0 = simd_sum(g0[r]);
      const float su0 = simd_sum(u0[r]);
      if (r0 + r < nr && lane == 0u) {
        const bfloat16_t g_bf = bfloat16_t(sg0 * sc_g);
        const bfloat16_t u_bf = bfloat16_t(su0 * sc_u);
        const float silu_g =
            float(bfloat16_t(float(g_bf) * float(sig_table[as_type<ushort>(g_bf)])));
        mid[size_t(r0 + r) * out_dim + oi] = bfloat16_t(silu_g * float(u_bf));
      }
    }
  }
}

inline void dp_conv2tap_side0(
    const device bfloat16_t* x,
    const device bfloat16_t* delta,
    const device bfloat16_t* base,
    device coherent(device) bfloat16_t* out,
    uint rows,
    uint hid,
    uint conv_group,
    uint gtid,
    uint total_threads) {
  const uint groups = hid / conv_group;
  const uint per_row = 4u * groups;
  const uint total = rows * hid;
  for (uint i = gtid; i < total; i += total_threads) {
    const uint t = i / hid;
    const uint ch = i - t * hid;
    const uint g = ch / conv_group;
    const float c0 = float(bfloat16_t(float(base[ch]) + float(delta[t * per_row + g])));
    float o = float(bfloat16_t(c0 * float(x[size_t(t) * hid + ch])));
    if (t >= 1u) {
      const float c1 =
          float(bfloat16_t(float(base[hid + ch]) + float(delta[t * per_row + groups + g])));
      const float p = float(bfloat16_t(c1 * float(x[size_t(t - 1u) * hid + ch])));
      o = float(bfloat16_t(o + p));
    }
    out[i] = bfloat16_t(o);
  }
}

// Fused 0-ULP RMSNorm (d=128) + NeoX RoPE in-place on one (row, head) in 1 simdgroup.
inline void dp_qknorm_rope_hd128(
    const device bfloat16_t* src_ptr,
    device coherent(device) bfloat16_t* dst_ptr,
    const device bfloat16_t* w,
    const device float* cs_row,
    const device float* sn_row,
    float eps,
    uint lane) {
  const float v0 = float(src_ptr[lane + 0u]);
  const float v1 = float(src_ptr[lane + 32u]);
  const float v2 = float(src_ptr[lane + 64u]);
  const float v3 = float(src_ptr[lane + 96u]);

  const float s0 = simd_sum(v0 * v0);
  const float s1 = simd_sum(v1 * v1);
  const float s2 = simd_sum(v2 * v2);
  const float s3 = simd_sum(v3 * v3);
  const float total = ((s0 + s1) + s2) + s3;
  const float inv = metal::precise::rsqrt(total / 128.0f + eps);

  const float a0 = float(bfloat16_t(float(w[lane + 0u]) * float(bfloat16_t(v0 * inv))));
  const float a1 = float(bfloat16_t(float(w[lane + 32u]) * float(bfloat16_t(v1 * inv))));
  const float b0 = float(bfloat16_t(float(w[lane + 64u]) * float(bfloat16_t(v2 * inv))));
  const float b1 = float(bfloat16_t(float(w[lane + 96u]) * float(bfloat16_t(v3 * inv))));

  const float c0 = cs_row[lane + 0u];
  const float sn0 = sn_row[lane + 0u];
  const float c1 = cs_row[lane + 32u];
  const float sn1 = sn_row[lane + 32u];

  dst_ptr[lane + 0u]  = bfloat16_t((a0 * c0) - (b0 * sn0));
  dst_ptr[lane + 64u] = bfloat16_t((b0 * c0) + (a0 * sn0));
  dst_ptr[lane + 32u] = bfloat16_t((a1 * c1) - (b1 * sn1));
  dst_ptr[lane + 96u] = bfloat16_t((b1 * c1) + (a1 * sn1));
}
