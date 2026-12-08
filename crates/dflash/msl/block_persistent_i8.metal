// ds_block_persistent_i8: macOS 27 1-launch persistent multi-layer DFlash2 INT8 megakernel.
// Low-register TO=2 GEMMs, SB=8 (4.3 KiB TG -> up to 4 TGs/core = 160 TGs), fused
// conv2tap(side=1,+resid)+rms_norm, single-loop fused gate+up+SiLU, and L2/SLC-coherent barriers.
//
// Templates: TR (1..=8), CAUSAL (bool)
// Inputs:  x0 (BF16), ring_buf (BF16), cs (F32), sn (F32), sig_table (BF16), desc (U8)
// Outputs: out (BF16), work_buf (BF16), att_part (F32), sync (U32)
// Launch:  grid = [n_tgs * 256, 1, 1], group = [256, 1, 1] (with PipelineHints { persistent: true, .. })
#pragma clang fp contract(off)

const device DflashPersistDesc* dp = reinterpret_cast<const device DflashPersistDesc*>(desc);
device coherent(device) bfloat16_t* wk_c =
    reinterpret_cast<device coherent(device) bfloat16_t*>(work_buf);
const device bfloat16_t* wk_r = work_buf;
device coherent(device) float* part_c =
    reinterpret_cast<device coherent(device) float*>(att_part);
const device float* part_r = att_part;
device coherent(device) atomic_uint* sy =
    reinterpret_cast<device coherent(device) atomic_uint*>(sync);

const uint tgid = threadgroup_position_in_grid.x;
const uint tid = thread_index_in_threadgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint lane = thread_index_in_simdgroup;
const uint n_tgs = dp->n_tgs;
const uint total_threads = n_tgs * 256u;
const uint gtid = tgid * 256u + tid;
const uint total_sgs = n_tgs * 8u;
const uint global_sg = tgid * 8u + sg;

const uint num_layers = dp->num_layers;
const uint rows = dp->rows;
const uint out_rows = dp->out_rows;
const uint ring_len = dp->ring_len;
const uint ring_phys = dp->ring_phys;
const uint ring_cap = dp->ring_cap;
const uint window = dp->window;
const uint nch = dp->nch;
const uint att_chunk = dp->chunk;
const ulong anchor = dp->anchor;
const ulong ring_pos = dp->ring_pos;
const float eps = dp->rms_eps;
const float scale = dp->attn_scale;

const uint hid = dp->hidden;
const uint inter_d = dp->inter;
const uint heads = dp->heads;
const uint kv_heads = dp->kv_heads;
const uint crw = dp->crows;
const uint conv_group = dp->conv_group;
const uint qw = heads * 128u;
const uint kvw = kv_heads * 128u;
const uint G = heads / kv_heads;
const uint rt = 8u / G;
constexpr uint SB = 16u;

// Disjoint 16-byte-aligned sub-buffer offsets inside single SLC-resident work_buf.
const size_t sz_h = size_t(rows) * hid;
const size_t sz_cr = size_t(rows) * crw;
const size_t sz_kv = size_t(rows) * kvw;
const size_t sz_q = size_t(rows) * qw;

const size_t off_x0    = 0u;
const size_t off_x1    = off_x0 + sz_h;
const size_t off_n     = off_x1 + sz_h;
const size_t off_delta = off_n + sz_h;
const size_t off_a     = off_delta + sz_cr;
const size_t off_k     = off_a + sz_h;
const size_t off_v     = off_k + sz_kv;
const size_t off_q     = off_v + sz_kv;
const size_t off_att   = off_q + sz_q;
const size_t off_o     = off_att + sz_q;
const size_t off_hres  = off_o + sz_h;
const size_t off_mid   = off_hres + sz_h;

// Total TG memory = 4 KiB (k_tile) + 4 KiB (v_tile) + 512 B (sc_buf) + 32 B (partial) = 8.53 KiB!
threadgroup bfloat16_t k_tile[SB * 128u];
threadgroup bfloat16_t v_tile[SB * 128u];
threadgroup float sc_buf[8u * SB];
threadgroup float partial[8];

uint sense = 0u;
const uint total_keys = ring_len + rows;
const uint cr_tiles = crw >> 1u;
const uint k_tiles = kvw >> 1u;
const uint q_tiles = qw >> 1u;
const uint kvq_tiles = k_tiles + k_tiles + q_tiles;
const uint h_tiles = hid >> 1u;

// Initial Layer 0 input_layernorm(x0 -> buf_n, rows, hid)
{
  const device bfloat16_t* in0 = reinterpret_cast<const device bfloat16_t*>(dp->layers[0].input_norm);
  for (uint row = tgid; row < rows; row += n_tgs) {
    dp_rms_norm_row(x0, in0, wk_c + off_n, row, hid, eps, tid, sg, lane, partial);
  }
  dp_grid_barrier(sy, sense, tid, n_tgs);
}

for (uint li = 0u; li < num_layers; ++li) {
  const device DflashLayerPtrs& lw = dp->layers[li];
  const uint r = (li + 1u == num_layers) ? out_rows : rows;
  const device bfloat16_t* cur_x_r =
      (li == 0u) ? x0 : (wk_r + ((li & 1u) ? off_x1 : off_x0));
  const size_t nxt_off = (li & 1u) ? off_x0 : off_x1;

  // Stage 1: attn_proj(buf_n -> buf_delta, rows, hid -> crw)
  for (uint tile = global_sg; tile < cr_tiles; tile += total_sgs) {
    dp_matmul_i8_tile2<TR>(
        lw.attn_proj_w, lw.attn_proj_s, wk_r + off_n, wk_c + off_delta, hid, crw, tile * 2u, rows,
        lane);
  }
  dp_grid_barrier(sy, sense, tid, n_tgs);

  // Stage 2: conv2tap(buf_n, buf_delta, attn_base, side=0 -> buf_a, rows, hid)
  const device bfloat16_t* abase = reinterpret_cast<const device bfloat16_t*>(lw.attn_base);
  dp_conv2tap_side0(
      wk_r + off_n, wk_r + off_delta, abase, wk_c + off_a, rows, hid, conv_group, gtid,
      total_threads);
  dp_grid_barrier(sy, sense, tid, n_tgs);

  // Stage 3: CONCURRENT k (rows) + v (rows) + q (r) INT8 GEMMs
  for (uint work = global_sg; work < kvq_tiles; work += total_sgs) {
    uint64_t wa, sa;
    device coherent(device) bfloat16_t* dst;
    uint od, o0, nr_this;
    if (work < k_tiles) {
      wa = lw.k_w; sa = lw.k_s; dst = wk_c + off_k; od = kvw; o0 = work * 2u; nr_this = rows;
    } else if (work < 2u * k_tiles) {
      wa = lw.v_w; sa = lw.v_s; dst = wk_c + off_v; od = kvw; o0 = (work - k_tiles) * 2u; nr_this = rows;
    } else {
      wa = lw.q_w; sa = lw.q_s; dst = wk_c + off_q; od = qw; o0 = (work - 2u * k_tiles) * 2u; nr_this = r;
    }
    dp_matmul_i8_tile2<TR>(wa, sa, wk_r + off_a, dst, hid, od, o0, nr_this, lane);
  }
  dp_grid_barrier(sy, sense, tid, n_tgs);

  // Stage 4: FUSED & CONCURRENT k_norm+RoPE + q_norm+RoPE
  const device bfloat16_t* kn_w = reinterpret_cast<const device bfloat16_t*>(lw.k_norm);
  const device bfloat16_t* qn_w = reinterpret_cast<const device bfloat16_t*>(lw.q_norm);
  const uint k_heads_tot = rows * kv_heads;
  const uint all_heads = k_heads_tot + r * heads;
  for (uint hi = global_sg; hi < all_heads; hi += total_sgs) {
    if (hi < k_heads_tot) {
      const uint row = hi / kv_heads;
      const size_t ho = off_k + size_t(hi) * 128u;
      dp_qknorm_rope_hd128(
          wk_r + ho, wk_c + ho, kn_w, cs + size_t(row) * 64u, sn + size_t(row) * 64u, eps, lane);
    } else {
      const uint qi = hi - k_heads_tot;
      const uint row = qi / heads;
      const size_t ho = off_q + size_t(qi) * 128u;
      dp_qknorm_rope_hd128(
          wk_r + ho, wk_c + ho, qn_w, cs + size_t(row) * 64u, sn + size_t(row) * 64u, eps, lane);
    }
  }
  dp_grid_barrier(sy, sense, tid, n_tgs);

  // Stage 5: KV-head-grouped FlashAttention-2 (SB=8 -> 4.3 KiB TG)
  const device bfloat16_t* rk = reinterpret_cast<const device bfloat16_t*>(lw.ring_k);
  const device bfloat16_t* rv = reinterpret_cast<const device bfloat16_t*>(lw.ring_v);
  const device bfloat16_t* buf_k_r = wk_r + off_k;
  const device bfloat16_t* buf_v_r = wk_r + off_v;
  const device bfloat16_t* buf_q_r = wk_r + off_q;
  device coherent(device) bfloat16_t* buf_att_c = wk_c + off_att;
  const uint n_row_tiles = (r + rt - 1u) / rt;
  const uint att_jobs = n_row_tiles * kv_heads * nch;
  threadgroup float* my_sc = sc_buf + sg * SB;
  const uint d0 = lane * 4u;

  for (uint job = tgid; job < att_jobs; job += n_tgs) {
    const uint ch = job % nch;
    const uint g_idx = job / nch;
    const uint tile = g_idx / kv_heads;
    const uint kvh = g_idx % kv_heads;
    const uint t = tile * rt + sg / G;
    const bool live = (t < r);
    const uint h = kvh * G + (sg % G);
    const size_t qb = (size_t(live ? t : 0u) * heads + h) * 128u;

    uint first_t = 0u;
    if (live && ring_len > 0u) {
      const ulong qpos = anchor + ulong(t);
      const ulong oldest = (qpos + 1ul > ulong(window)) ? (qpos + 1ul - ulong(window)) : 0ul;
      first_t = (oldest > ring_pos) ? uint(min(oldest - ring_pos, ulong(ring_len))) : 0u;
    }
    const uint last_t = CAUSAL ? min(ring_len + t + 1u, total_keys) : total_keys;
    const uint ca = ch * att_chunk;
    const uint cb = (nch == 1u) ? total_keys : min(ca + att_chunk, total_keys);

    float4 q4 = live ? float4(float(buf_q_r[qb + d0 + 0u]), float(buf_q_r[qb + d0 + 1u]),
                              float(buf_q_r[qb + d0 + 2u]), float(buf_q_r[qb + d0 + 3u])) * scale
                     : float4(0.0f);
    float m = -INFINITY;
    float l = 0.0f;
    float4 o4 = float4(0.0f);

    for (uint base = ca; base < cb; base += SB) {
      const uint n = min(SB, cb - base);
      const uint total_e = n * 128u;
      for (uint e = tid; e < total_e; e += 256u) {
        const uint ki = e >> 7u;
        const uint d = e & 127u;
        const uint j = base + ki;
        if (j < ring_len) {
          const uint phys = (ring_phys + j) % ring_cap;
          const size_t off = (size_t(phys) * kv_heads + kvh) * 128u + d;
          k_tile[e] = rk[off];
          v_tile[e] = rv[off];
        } else {
          const size_t off = (size_t(j - ring_len) * kv_heads + kvh) * 128u + d;
          k_tile[e] = buf_k_r[off];
          v_tile[e] = buf_v_r[off];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (live && base + n > first_t && base < last_t) {
        const uint k0 = (first_t > base) ? (first_t - base) : 0u;
        const uint k1 = (last_t < base + n) ? (last_t - base) : n;
        float tile_m = -INFINITY;
        for (uint ki = k0; ki < k1; ++ki) {
          const uint kb = ki * 128u + d0;
          const float4 k4 = float4(float(k_tile[kb + 0u]), float(k_tile[kb + 1u]),
                                   float(k_tile[kb + 2u]), float(k_tile[kb + 3u]));
          const float sj =
              simd_sum(fma(q4.x, k4.x, fma(q4.y, k4.y, fma(q4.z, k4.z, q4.w * k4.w))));
          if (lane == 0u) {
            my_sc[ki] = sj;
          }
          tile_m = max(tile_m, sj);
        }
        if (tile_m > m) {
          const float al = metal::exp(m - tile_m);
          l = l * al;
          o4 = o4 * al;
          m = tile_m;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const bool in_blk = (lane >= k0 && lane < k1);
        const float pj_lane = in_blk ? metal::exp(my_sc[lane] - m) : 0.0f;
        if (lane < SB) {
          my_sc[lane] = pj_lane;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        l = l + simd_sum(pj_lane);
        for (uint ki = k0; ki < k1; ++ki) {
          const float pj = my_sc[ki];
          const uint vb = ki * 128u + d0;
          const float4 v4 = float4(float(v_tile[vb + 0u]), float(v_tile[vb + 1u]),
                                   float(v_tile[vb + 2u]), float(v_tile[vb + 3u]));
          o4 = fma(pj, v4, o4);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (live) {
      if (nch == 1u) {
        const float inv_l = 1.0f / l;
        buf_att_c[qb + d0 + 0u] = bfloat16_t(o4.x * inv_l);
        buf_att_c[qb + d0 + 1u] = bfloat16_t(o4.y * inv_l);
        buf_att_c[qb + d0 + 2u] = bfloat16_t(o4.z * inv_l);
        buf_att_c[qb + d0 + 3u] = bfloat16_t(o4.w * inv_l);
      } else {
        const size_t qr = size_t(t) * heads + h;
        const size_t pb = (qr * nch + ch) * 130u;
        if (lane == 0u) {
          part_c[pb + 0u] = m;
          part_c[pb + 1u] = l;
        }
        part_c[pb + 2u + d0 + 0u] = o4.x;
        part_c[pb + 2u + d0 + 1u] = o4.y;
        part_c[pb + 2u + d0 + 2u] = o4.z;
        part_c[pb + 2u + d0 + 3u] = o4.w;
      }
    }
  }
  dp_grid_barrier(sy, sense, tid, n_tgs);

  // Stage 5b (only when nch > 1): fold multi-chunk attention partials into buf_att
  if (nch > 1u) {
    const uint q_tot = r * heads;
    for (uint qr = global_sg; qr < q_tot; qr += total_sgs) {
      float M = -INFINITY;
      float L = 0.0f;
      float4 O = float4(0.0f);
      for (uint ch = 0u; ch < nch; ++ch) {
        const size_t pb = (size_t(qr) * nch + ch) * 130u;
        const float lc = part_r[pb + 1u];
        if (lc == 0.0f) continue;
        const float mc = part_r[pb + 0u];
        if (mc > M) {
          const float al = metal::exp(M - mc);
          L = L * al;
          O = O * al;
          M = mc;
        }
        const float be = metal::exp(mc - M);
        L = fma(lc, be, L);
        O.x = fma(part_r[pb + 2u + d0 + 0u], be, O.x);
        O.y = fma(part_r[pb + 2u + d0 + 1u], be, O.y);
        O.z = fma(part_r[pb + 2u + d0 + 2u], be, O.z);
        O.w = fma(part_r[pb + 2u + d0 + 3u], be, O.w);
      }
      const float inv_l = 1.0f / L;
      const size_t ob = size_t(qr) * 128u + d0;
      buf_att_c[ob + 0u] = bfloat16_t(O.x * inv_l);
      buf_att_c[ob + 1u] = bfloat16_t(O.y * inv_l);
      buf_att_c[ob + 2u] = bfloat16_t(O.z * inv_l);
      buf_att_c[ob + 3u] = bfloat16_t(O.w * inv_l);
    }
    dp_grid_barrier(sy, sense, tid, n_tgs);
  }

  // Stage 6: o_proj(buf_att -> buf_o, r, qw -> hid)
  for (uint tile = global_sg; tile < h_tiles; tile += total_sgs) {
    dp_matmul_i8_tile2<TR>(lw.o_w, lw.o_s, wk_r + off_att, wk_c + off_o, qw, hid, tile * 2u, r, lane);
  }
  dp_grid_barrier(sy, sense, tid, n_tgs);

  // Stage 7: FUSED conv2tap(buf_o, side=1, +cur_x -> buf_hres) + post_attention_layernorm(-> buf_n)
  const device bfloat16_t* p_norm = reinterpret_cast<const device bfloat16_t*>(lw.post_norm);
  for (uint row = tgid; row < r; row += n_tgs) {
    dp_conv2tap_resid_rms_row(
        wk_r + off_o, wk_r + off_delta, abase, cur_x_r, p_norm, wk_c + off_hres, wk_r + off_hres,
        wk_c + off_n, row, hid, conv_group, eps, tid, sg, lane, partial);
  }
  dp_grid_barrier(sy, sense, tid, n_tgs);

  // Stage 8: mlp_proj(buf_n -> buf_delta, r, hid -> crw)
  for (uint tile = global_sg; tile < cr_tiles; tile += total_sgs) {
    dp_matmul_i8_tile2<TR>(
        lw.mlp_proj_w, lw.mlp_proj_s, wk_r + off_n, wk_c + off_delta, hid, crw, tile * 2u, r, lane);
  }
  dp_grid_barrier(sy, sense, tid, n_tgs);

  // Stage 9: conv2tap(buf_n, buf_delta, mlp_base, side=0 -> buf_a, r, hid)
  const device bfloat16_t* mbase = reinterpret_cast<const device bfloat16_t*>(lw.mlp_base);
  dp_conv2tap_side0(
      wk_r + off_n, wk_r + off_delta, mbase, wk_c + off_a, r, hid, conv_group, gtid, total_threads);
  dp_grid_barrier(sy, sense, tid, n_tgs);

  // Stage 10: ULTRA-LOW-REG FUSED gate + up + silu_mul(buf_a -> buf_mid, r, hid -> inter_d)
  for (uint oi = global_sg; oi < inter_d; oi += total_sgs) {
    dp_gate_up_silu_i8_tile1<TR>(
        lw.gate_w, lw.gate_s, lw.up_w, lw.up_s, wk_r + off_a, sig_table, wk_c + off_mid, hid,
        inter_d, oi, r, lane);
  }
  dp_grid_barrier(sy, sense, tid, n_tgs);

  // Stage 11: down_proj(buf_mid -> buf_o, r, inter_d -> hid)
  for (uint tile = global_sg; tile < h_tiles; tile += total_sgs) {
    dp_matmul_i8_tile2<TR>(
        lw.down_w, lw.down_s, wk_r + off_mid, wk_c + off_o, inter_d, hid, tile * 2u, r, lane);
  }
  dp_grid_barrier(sy, sense, tid, n_tgs);

  // Stage 12: FUSED conv2tap(buf_o, side=1, +buf_hres -> nxt_x) + next layer input_norm (or final_norm -> out!)
  if (li + 1u < num_layers) {
    const device bfloat16_t* next_in_norm =
        reinterpret_cast<const device bfloat16_t*>(dp->layers[li + 1u].input_norm);
    for (uint row = tgid; row < r; row += n_tgs) {
      dp_conv2tap_resid_rms_row(
          wk_r + off_o, wk_r + off_delta, mbase, wk_r + off_hres, next_in_norm, wk_c + nxt_off,
          wk_r + nxt_off, wk_c + off_n, row, hid, conv_group, eps, tid, sg, lane, partial);
    }
    dp_grid_barrier(sy, sense, tid, n_tgs);
  } else {
    const device bfloat16_t* f_norm = reinterpret_cast<const device bfloat16_t*>(dp->final_norm);
    for (uint row = tgid; row < out_rows; row += n_tgs) {
      dp_conv2tap_resid_rms_row(
          wk_r + off_o, wk_r + off_delta, mbase, wk_r + off_hres, f_norm, wk_c + nxt_off,
          wk_r + nxt_off, out, row, hid, conv_group, eps, tid, sg, lane, partial);
    }
  }
}
