"""Clean-room fused CUDA kernels for Direct-L1 circular Viterbi (RTN, Streaming Lookahead LDLQ & Weighted CD).

Compiles lazily via `torch.utils.cpp_extension.load_inline` on CUDA GPUs and caches the loaded
extension in-process. Eliminates the millions of eager Python kernel launches that bottleneck
multi-layer 40-layer Qwen4 sweeps and Streaming-LDLQ quantization on NVIDIA Blackwell/Ampere/Hopper.
"""

from __future__ import annotations

import os
import sys
import traceback
from typing import Any, Optional, Tuple

_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

constexpr size_t RTN_STATIC_SMEM_PAD = 18944;
constexpr size_t LDLQ_STATIC_SMEM_PAD = 12288;
constexpr size_t WEIGHTED_STATIC_SMEM_PAD = 20992;

__global__ void dl1_rtn_viterbi_kernel(
    const float* __restrict__ blks,     // [R, 256]
    const int8_t* __restrict__ tbl_i8,  // [n_entries, v_width]
    int16_t* __restrict__ pf_out,       // [R, steps]
    int8_t* __restrict__ q_out,         // [R, 256]
    uint16_t* __restrict__ bp_global,   // [gridDim.x, steps * n_states] when steps * n_states > 8192, else nullptr
    int R,
    float inv_c_rms,
    int v_width,
    int l_bits,
    int f_bits
) {
    const int steps = 256 / v_width;
    const int s_bits = l_bits - f_bits;
    const int n_states = 1 << s_bits;
    const int n_fresh = 1 << f_bits;
    const int n_entries = 1 << l_bits;

    extern __shared__ int8_t s_tbl[];
    __shared__ float s_dp[2][256];
    __shared__ float s_rval[8];
    __shared__ int s_ridx[8];
    __shared__ uint16_t s_bp[8192];
    __shared__ int s_forced_end;

    const int tid = threadIdx.x;
    for (int i = tid; i < n_entries * v_width; i += 256) {
        s_tbl[i] = tbl_i8[i];
    }
    __syncthreads();

    const char2* s_tbl2 = reinterpret_cast<const char2*>(s_tbl);
    const char4* s_tbl4 = reinterpret_cast<const char4*>(s_tbl);
    uint16_t* bp = (steps * n_states <= 8192)
        ? s_bp
        : (bp_global + static_cast<size_t>(blockIdx.x) * steps * n_states);

    const float inv_c2 = inv_c_rms * inv_c_rms;
    const float m2_inv_c = -2.0f * inv_c_rms;

    for (int r = blockIdx.x; r < R; r += gridDim.x) {
        const float* blk_row = blks + static_cast<size_t>(r) * 256;

        for (int pass_i = 0; pass_i < 2; ++pass_i) {
            if (tid < n_states) {
                if (pass_i == 0) {
                    s_dp[0][tid] = 0.0f;
                } else {
                    s_dp[0][tid] = (tid == s_forced_end) ? 0.0f : 1e30f;
                }
            }
            __syncthreads();

            for (int st = 0; st < steps; ++st) {
                const float* cur_dp = s_dp[st & 1];
                float* nxt_dp = s_dp[(st & 1) ^ 1];

                const float xm0 = blk_row[st * v_width + 0] * m2_inv_c;
                const float xm1 = blk_row[st * v_width + 1] * m2_inv_c;
                const float xm2 = (v_width == 4) ? (blk_row[st * v_width + 2] * m2_inv_c) : 0.0f;
                const float xm3 = (v_width == 4) ? (blk_row[st * v_width + 3] * m2_inv_c) : 0.0f;

                if (f_bits >= s_bits) {
                    const int tpn = 256 / n_states;
                    const int ns = tid / tpn;
                    const int lg = tid % tpn;
                    const int lo_bits = f_bits - s_bits;

                    float best_v = 1e38f;
                    int best_i = 0;
                    for (int idx = lg; idx < n_fresh; idx += tpn) {
                        const int ps = idx & (n_states - 1);
                        const float dp_ps = cur_dp[ps];
                        if (dp_ps >= 1e29f) {
                            continue;
                        }
                        const int q = (ns << f_bits) | idx;
                        float c;
                        if (v_width == 2) {
                            const char2 tv = s_tbl2[q];
                            const float t0 = static_cast<float>(tv.x);
                            const float t1 = static_cast<float>(tv.y);
                            c = fmaf(t0, fmaf(t0, inv_c2, xm0), t1 * fmaf(t1, inv_c2, xm1));
                        } else {
                            const char4 tv = s_tbl4[q];
                            const float t0 = static_cast<float>(tv.x);
                            const float t1 = static_cast<float>(tv.y);
                            const float t2 = static_cast<float>(tv.z);
                            const float t3 = static_cast<float>(tv.w);
                            c = fmaf(t0, fmaf(t0, inv_c2, xm0),
                                fmaf(t1, fmaf(t1, inv_c2, xm1),
                                fmaf(t2, fmaf(t2, inv_c2, xm2), t3 * fmaf(t3, inv_c2, xm3))));
                        }
                        const float cand = c + dp_ps;
                        if (cand < best_v || (cand == best_v && idx < best_i)) {
                            best_v = cand;
                            best_i = idx;
                        }
                    }

                    const int w_lim = (tpn < 32) ? tpn : 32;
                    for (int off = w_lim >> 1; off > 0; off >>= 1) {
                        const float ov = __shfl_down_sync(0xffffffff, best_v, off, w_lim);
                        const int oi = __shfl_down_sync(0xffffffff, best_i, off, w_lim);
                        if (ov < best_v || (ov == best_v && oi < best_i)) {
                            best_v = ov;
                            best_i = oi;
                        }
                    }

                    if (tpn == 64) {
                        if ((tid & 31) == 0) {
                            s_rval[tid >> 5] = best_v;
                            s_ridx[tid >> 5] = best_i;
                        }
                        __syncthreads();
                        if (lg == 0) {
                            const int w1 = (tid >> 5) + 1;
                            const float ov = s_rval[w1];
                            const int oi = s_ridx[w1];
                            if (ov < best_v || (ov == best_v && oi < best_i)) {
                                best_v = ov;
                                best_i = oi;
                            }
                        }
                    }

                    if (lg == 0) {
                        const int lo_f = best_i >> s_bits;
                        const int ps = best_i & (n_states - 1);
                        const int pf = (ns << lo_bits) | lo_f;
                        nxt_dp[ns] = (best_v >= 1e29f) ? 1e30f : best_v;
                        if (pass_i == 1) {
                            bp[st * n_states + ns] = static_cast<uint16_t>((pf << s_bits) | ps);
                        }
                    }
                } else {
                    if (tid < n_states) {
                        const int ns = tid;
                        const int rem = s_bits - f_bits;
                        const int hi_ps = ns & ((1 << rem) - 1);
                        const int pf = ns >> rem;

                        float best_v = 1e38f;
                        int best_lo = 0;
                        for (int lo_ps = 0; lo_ps < n_fresh; ++lo_ps) {
                            const int ps = (hi_ps << f_bits) | lo_ps;
                            const float dp_ps = cur_dp[ps];
                            if (dp_ps >= 1e29f) {
                                continue;
                            }
                            const int q = (ns << f_bits) | lo_ps;
                            float c;
                            if (v_width == 2) {
                                const char2 tv = s_tbl2[q];
                                const float t0 = static_cast<float>(tv.x);
                                const float t1 = static_cast<float>(tv.y);
                                c = fmaf(t0, fmaf(t0, inv_c2, xm0), t1 * fmaf(t1, inv_c2, xm1));
                            } else {
                                const char4 tv = s_tbl4[q];
                                const float t0 = static_cast<float>(tv.x);
                                const float t1 = static_cast<float>(tv.y);
                                const float t2 = static_cast<float>(tv.z);
                                const float t3 = static_cast<float>(tv.w);
                                c = fmaf(t0, fmaf(t0, inv_c2, xm0),
                                    fmaf(t1, fmaf(t1, inv_c2, xm1),
                                    fmaf(t2, fmaf(t2, inv_c2, xm2), t3 * fmaf(t3, inv_c2, xm3))));
                            }
                            const float cand = c + dp_ps;
                            if (cand < best_v || (cand == best_v && lo_ps < best_lo)) {
                                best_v = cand;
                                best_lo = lo_ps;
                            }
                        }
                        const int ps = (hi_ps << f_bits) | best_lo;
                        nxt_dp[ns] = (best_v >= 1e29f) ? 1e30f : best_v;
                        if (pass_i == 1) {
                            bp[st * n_states + ns] = static_cast<uint16_t>((pf << s_bits) | ps);
                        }
                    }
                }
                __syncthreads();
            }

            if (pass_i == 0) {
                if (tid == 0) {
                    const float* fin_dp = s_dp[steps & 1];
                    float bv = fin_dp[0];
                    int bi = 0;
                    for (int s = 1; s < n_states; ++s) {
                        if (fin_dp[s] < bv) {
                            bv = fin_dp[s];
                            bi = s;
                        }
                    }
                    s_forced_end = bi;
                }
                __syncthreads();
            } else {
                if (tid == 0) {
                    int st_cur = s_forced_end;
                    int16_t* pf_row = pf_out + static_cast<size_t>(r) * steps;
                    int8_t* q_row = q_out + static_cast<size_t>(r) * 256;
                    for (int st = steps - 1; st >= 0; --st) {
                        const uint16_t pk = bp[st * n_states + st_cur];
                        const int ps = static_cast<int>(pk & (n_states - 1));
                        const int pf = static_cast<int>(pk >> s_bits);
                        const int q_idx = (pf << s_bits) | ps;
                        pf_row[st] = static_cast<int16_t>(pf);
                        for (int a = 0; a < v_width; ++a) {
                            q_row[st * v_width + a] = s_tbl[q_idx * v_width + a];
                        }
                        st_cur = ps;
                    }
                }
                __syncthreads();
            }
        }
    }
}

__global__ void dl1_ldlq_lookahead_kernel(
    const float* __restrict__ w_work,       // [B, N, K]
    const float* __restrict__ y_static_add, // [total_steps, B, N, v_width]
    const float* __restrict__ inv_s_eff,    // [B, N]
    const float* __restrict__ m_loc_all,    // [total_steps, B, v_width, v_width]
    const float* __restrict__ d_loc_all,    // [total_steps, B, v_width]
    const int32_t* __restrict__ cur_state,  // [B * N]
    const int8_t* __restrict__ tbl_i8,      // [n_entries, v_width]
    int8_t* __restrict__ q_step_out,        // [B, N, v_width]
    int16_t* __restrict__ pf_out,           // [B, N]
    int32_t* __restrict__ next_state_out,   // [B * N]
    int B,
    int N,
    int K,
    int jb0,
    int g_step0,
    int win_len,
    int force_zero_end,
    float inv_c_rms,
    int v_width,
    int l_bits,
    int f_bits
) {
    const int s_bits = l_bits - f_bits;
    const int n_states = 1 << s_bits;
    const int n_fresh = 1 << f_bits;
    const int n_entries = 1 << l_bits;
    const int r_tot = B * N;

    extern __shared__ int8_t s_tbl[];
    __shared__ float s_dp[2][256];
    __shared__ float s_rval[8];
    __shared__ int s_ridx[8];
    __shared__ uint16_t s_bp[4096]; // supports win_len <= 16, n_states <= 256
    __shared__ float s_y[16][4];
    __shared__ float s_d[16][4];
    __shared__ float s_m[16][16];

    const int tid = threadIdx.x;
    for (int i = tid; i < n_entries * v_width; i += 256) {
        s_tbl[i] = tbl_i8[i];
    }
    __syncthreads();

    const char2* s_tbl2 = reinterpret_cast<const char2*>(s_tbl);
    const char4* s_tbl4 = reinterpret_cast<const char4*>(s_tbl);
    const int vv = v_width * v_width;
    const int tot_v = win_len * v_width;
    const int tot_m = win_len * vv;

    for (int r = blockIdx.x; r < r_tot; r += gridDim.x) {
        const int b = r / N;
        const int n = r % N;
        const float inv_s = inv_s_eff[r];
        const int cs = cur_state[r];

        if (tid < n_states) {
            s_dp[0][tid] = (tid == cs) ? 0.0f : 1e30f;
        }
        if (tid < tot_v) {
            const int wi = tid / v_width;
            const int a = tid - wi * v_width;
            const int g_step = g_step0 + wi;
            const int jb = jb0 + wi * v_width;
            const size_t ys_idx = (((static_cast<size_t>(g_step) * B + b) * N + n) * v_width) + a;
            const size_t ww_idx = static_cast<size_t>(r) * K + jb + a;
            s_y[wi][a] = (w_work[ww_idx] + y_static_add[ys_idx]) * inv_s;
            s_d[wi][a] = d_loc_all[(static_cast<size_t>(g_step) * B + b) * v_width + a];
        }
        if (tid < tot_m) {
            const int wi = tid / vv;
            const int ma = tid - wi * vv;
            const int g_step = g_step0 + wi;
            s_m[wi][ma] = m_loc_all[(static_cast<size_t>(g_step) * B + b) * vv + ma] * inv_c_rms;
        }
        __syncthreads();

        for (int w_i = 0; w_i < win_len; ++w_i) {
            const float* cur_dp = s_dp[w_i & 1];
            float* nxt_dp = s_dp[(w_i & 1) ^ 1];

            float a00 = 0.0f, a11 = 0.0f, a01 = 0.0f, b0 = 0.0f, b1 = 0.0f;
            float my0 = 0.0f, my1 = 0.0f, my2 = 0.0f, my3 = 0.0f;
            if (v_width == 2) {
                const float m00s = s_m[w_i][0], m01s = s_m[w_i][1];
                const float m10s = s_m[w_i][2], m11s = s_m[w_i][3];
                const float d0 = s_d[w_i][0], d1 = s_d[w_i][1];
                const float y0 = s_y[w_i][0], y1 = s_y[w_i][1];
                a00 = d0 * m00s * m00s + d1 * m01s * m01s;
                a11 = d0 * m10s * m10s + d1 * m11s * m11s;
                a01 = 2.0f * (d0 * m00s * m10s + d1 * m01s * m11s);
                b0  = -2.0f * (d0 * m00s * y0 + d1 * m01s * y1);
                b1  = -2.0f * (d0 * m10s * y0 + d1 * m11s * y1);
            } else {
                my0 = -2.0f * s_y[w_i][0];
                my1 = -2.0f * s_y[w_i][1];
                my2 = -2.0f * s_y[w_i][2];
                my3 = -2.0f * s_y[w_i][3];
            }

            if (f_bits >= s_bits) {
                const int tpn = 256 / n_states;
                const int ns = tid / tpn;
                const int lg = tid % tpn;
                const int lo_bits = f_bits - s_bits;

                float best_v = 1e38f;
                int best_i = 0;
                for (int idx = lg; idx < n_fresh; idx += tpn) {
                    const int ps = idx & (n_states - 1);
                    const float dp_ps = cur_dp[ps];
                    if (dp_ps >= 1e29f) {
                        continue;
                    }
                    const int q = (ns << f_bits) | idx;
                    float c = 0.0f;
                    if (v_width == 2) {
                        const char2 tv = s_tbl2[q];
                        const float t0 = static_cast<float>(tv.x);
                        const float t1 = static_cast<float>(tv.y);
                        c = fmaf(t0, fmaf(a00, t0, fmaf(a01, t1, b0)), t1 * fmaf(a11, t1, b1));
                    } else {
                        const char4 tv = s_tbl4[q];
                        const float u0 = static_cast<float>(tv.x);
                        const float u1 = static_cast<float>(tv.y);
                        const float u2 = static_cast<float>(tv.z);
                        const float u3 = static_cast<float>(tv.w);
                        const float* mw = s_m[w_i];
                        const float* dw = s_d[w_i];
                        const float ce0 = fmaf(u0, mw[0], fmaf(u1, mw[4], fmaf(u2, mw[8], u3 * mw[12])));
                        const float ce1 = fmaf(u0, mw[1], fmaf(u1, mw[5], fmaf(u2, mw[9], u3 * mw[13])));
                        const float ce2 = fmaf(u0, mw[2], fmaf(u1, mw[6], fmaf(u2, mw[10], u3 * mw[14])));
                        const float ce3 = fmaf(u0, mw[3], fmaf(u1, mw[7], fmaf(u2, mw[11], u3 * mw[15])));
                        c = dw[0] * ce0 * (ce0 + my0)
                          + dw[1] * ce1 * (ce1 + my1)
                          + dw[2] * ce2 * (ce2 + my2)
                          + dw[3] * ce3 * (ce3 + my3);
                    }
                    const float cand = c + dp_ps;
                    if (cand < best_v || (cand == best_v && idx < best_i)) {
                        best_v = cand;
                        best_i = idx;
                    }
                }

                const int w_lim = (tpn < 32) ? tpn : 32;
                for (int off = w_lim >> 1; off > 0; off >>= 1) {
                    const float ov = __shfl_down_sync(0xffffffff, best_v, off, w_lim);
                    const int oi = __shfl_down_sync(0xffffffff, best_i, off, w_lim);
                    if (ov < best_v || (ov == best_v && oi < best_i)) {
                        best_v = ov;
                        best_i = oi;
                    }
                }

                if (tpn == 64) {
                    if ((tid & 31) == 0) {
                        s_rval[tid >> 5] = best_v;
                        s_ridx[tid >> 5] = best_i;
                    }
                    __syncthreads();
                    if (lg == 0) {
                        const int w1 = (tid >> 5) + 1;
                        const float ov = s_rval[w1];
                        const int oi = s_ridx[w1];
                        if (ov < best_v || (ov == best_v && oi < best_i)) {
                            best_v = ov;
                            best_i = oi;
                        }
                    }
                }

                if (lg == 0) {
                    const int lo_f = best_i >> s_bits;
                    const int ps = best_i & (n_states - 1);
                    const int pf = (ns << lo_bits) | lo_f;
                    nxt_dp[ns] = (best_v >= 1e29f) ? 1e30f : best_v;
                    s_bp[w_i * n_states + ns] = static_cast<uint16_t>((pf << s_bits) | ps);
                }
            } else {
                if (tid < n_states) {
                    const int ns = tid;
                    const int rem = s_bits - f_bits;
                    const int hi_ps = ns & ((1 << rem) - 1);
                    const int pf = ns >> rem;

                    float best_v = 1e38f;
                    int best_lo = 0;
                    for (int lo_ps = 0; lo_ps < n_fresh; ++lo_ps) {
                        const int ps = (hi_ps << f_bits) | lo_ps;
                        const float dp_ps = cur_dp[ps];
                        if (dp_ps >= 1e29f) {
                            continue;
                        }
                        const int q = (ns << f_bits) | lo_ps;
                        float c = 0.0f;
                        if (v_width == 2) {
                            const char2 tv = s_tbl2[q];
                            const float t0 = static_cast<float>(tv.x);
                            const float t1 = static_cast<float>(tv.y);
                            c = fmaf(t0, fmaf(a00, t0, fmaf(a01, t1, b0)), t1 * fmaf(a11, t1, b1));
                        } else {
                            const char4 tv = s_tbl4[q];
                            const float u0 = static_cast<float>(tv.x);
                            const float u1 = static_cast<float>(tv.y);
                            const float u2 = static_cast<float>(tv.z);
                            const float u3 = static_cast<float>(tv.w);
                            const float* mw = s_m[w_i];
                            const float* dw = s_d[w_i];
                            const float ce0 = fmaf(u0, mw[0], fmaf(u1, mw[4], fmaf(u2, mw[8], u3 * mw[12])));
                            const float ce1 = fmaf(u0, mw[1], fmaf(u1, mw[5], fmaf(u2, mw[9], u3 * mw[13])));
                            const float ce2 = fmaf(u0, mw[2], fmaf(u1, mw[6], fmaf(u2, mw[10], u3 * mw[14])));
                            const float ce3 = fmaf(u0, mw[3], fmaf(u1, mw[7], fmaf(u2, mw[11], u3 * mw[15])));
                            c = dw[0] * ce0 * (ce0 + my0)
                              + dw[1] * ce1 * (ce1 + my1)
                              + dw[2] * ce2 * (ce2 + my2)
                              + dw[3] * ce3 * (ce3 + my3);
                        }
                        const float cand = c + dp_ps;
                        if (cand < best_v || (cand == best_v && lo_ps < best_lo)) {
                            best_v = cand;
                            best_lo = lo_ps;
                        }
                    }
                    const int ps = (hi_ps << f_bits) | best_lo;
                    nxt_dp[ns] = (best_v >= 1e29f) ? 1e30f : best_v;
                    s_bp[w_i * n_states + ns] = static_cast<uint16_t>((pf << s_bits) | ps);
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            const float* fin_dp = s_dp[win_len & 1];
            int st_cur = 0;
            if (!force_zero_end) {
                float bv = fin_dp[0];
                for (int s = 1; s < n_states; ++s) {
                    if (fin_dp[s] < bv) {
                        bv = fin_dp[s];
                        st_cur = s;
                    }
                }
            }
            int chosen_pf = 0;
            int chosen_q = 0;
            int next_st = 0;
            for (int w_i = win_len - 1; w_i >= 0; --w_i) {
                const uint16_t pk = s_bp[w_i * n_states + st_cur];
                const int ps = static_cast<int>(pk & (n_states - 1));
                const int pf = static_cast<int>(pk >> s_bits);
                if (w_i == 0) {
                    chosen_pf = pf;
                    chosen_q = (pf << s_bits) | ps;
                    next_st = st_cur;
                }
                st_cur = ps;
            }
            pf_out[r] = static_cast<int16_t>(chosen_pf);
            next_state_out[r] = static_cast<int32_t>(next_st);
            for (int a = 0; a < v_width; ++a) {
                q_step_out[static_cast<size_t>(r) * v_width + a] = s_tbl[chosen_q * v_width + a];
            }
        }
        __syncthreads();
    }
}

} // namespace

std::vector<torch::Tensor> dl1_rtn_viterbi_cuda(
    torch::Tensor blks,
    torch::Tensor tbl_i8,
    torch::Tensor c_n2,
    double c_rms,
    int64_t v_width,
    int64_t l_bits,
    int64_t f_bits
) {
    TORCH_CHECK(blks.is_cuda() && blks.is_contiguous(), "blks must be contiguous CUDA tensor");
    TORCH_CHECK(tbl_i8.is_cuda() && tbl_i8.is_contiguous(), "tbl_i8 must be contiguous CUDA tensor");
    TORCH_CHECK(c_n2.is_cuda() && c_n2.is_contiguous(), "c_n2 must be contiguous CUDA tensor");
    TORCH_CHECK(v_width == 2 || v_width == 4, "v_width must be 2 or 4");
    const int64_t R = blks.size(0);
    const int64_t steps = 256 / v_width;
    const int64_t s_bits = l_bits - f_bits;
    TORCH_CHECK(s_bits >= 2 && s_bits <= 8, "unsupported state_bits (must be 2..=8)");
    const int64_t n_states = 1LL << s_bits;
    const int64_t n_entries = 1LL << l_bits;

    auto pf_out = torch::empty({R, steps}, blks.options().dtype(torch::kInt16));
    auto q_out = torch::empty({R, 256}, blks.options().dtype(torch::kInt8));
    if (R == 0) {
        return {pf_out, q_out};
    }

    const int blocks = static_cast<int>(R < 4096 ? R : 4096);
    torch::Tensor bp_global;
    uint16_t* bp_ptr = nullptr;
    if (steps * n_states > 8192) {
        bp_global = torch::empty({blocks, steps * n_states}, blks.options().dtype(torch::kInt16));
        bp_ptr = reinterpret_cast<uint16_t*>(bp_global.data_ptr<int16_t>());
    }

    const size_t dyn_smem = static_cast<size_t>(n_entries) * static_cast<size_t>(v_width);
    if (dyn_smem + RTN_STATIC_SMEM_PAD > 49152) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            dl1_rtn_viterbi_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(dyn_smem)
        ));
    }

    dl1_rtn_viterbi_kernel<<<blocks, 256, dyn_smem, at::cuda::getCurrentCUDAStream()>>>(
        blks.data_ptr<float>(),
        tbl_i8.data_ptr<int8_t>(),
        pf_out.data_ptr<int16_t>(),
        q_out.data_ptr<int8_t>(),
        bp_ptr,
        static_cast<int>(R),
        static_cast<float>(1.0 / c_rms),
        static_cast<int>(v_width),
        static_cast<int>(l_bits),
        static_cast<int>(f_bits)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {pf_out, q_out};
}

std::vector<torch::Tensor> dl1_ldlq_lookahead_cuda(
    torch::Tensor w_work,
    torch::Tensor y_static_add,
    torch::Tensor inv_s_eff,
    torch::Tensor m_loc_all,
    torch::Tensor d_loc_all,
    torch::Tensor cur_state,
    torch::Tensor tbl_i8,
    double c_rms,
    int64_t jb0,
    int64_t g_step0,
    int64_t win_len,
    bool force_zero_end,
    int64_t v_width,
    int64_t l_bits,
    int64_t f_bits
) {
    TORCH_CHECK(win_len >= 1 && win_len <= 16, "win_len must be in [1, 16]");
    TORCH_CHECK(v_width == 2 || v_width == 4, "v_width must be 2 or 4");
    const int64_t s_bits = l_bits - f_bits;
    TORCH_CHECK(s_bits >= 2 && s_bits <= 8, "unsupported state_bits (must be 2..=8)");
    TORCH_CHECK(w_work.is_cuda() && w_work.is_contiguous(), "w_work must be contiguous CUDA tensor");
    const int64_t B = w_work.size(0);
    const int64_t N = w_work.size(1);
    const int64_t K = w_work.size(2);
    const int64_t r_tot = B * N;

    auto q_step_out = torch::empty({B, N, v_width}, w_work.options().dtype(torch::kInt8));
    auto pf_out = torch::empty({B, N}, w_work.options().dtype(torch::kInt16));
    auto next_state_out = torch::empty({r_tot}, cur_state.options().dtype(torch::kInt32));
    if (r_tot == 0) {
        return {q_step_out, pf_out, next_state_out};
    }

    const int blocks = static_cast<int>(r_tot < 4096 ? r_tot : 4096);
    const size_t dyn_smem = (static_cast<size_t>(1) << l_bits) * static_cast<size_t>(v_width);
    if (dyn_smem + LDLQ_STATIC_SMEM_PAD > 49152) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            dl1_ldlq_lookahead_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(dyn_smem)
        ));
    }
    dl1_ldlq_lookahead_kernel<<<blocks, 256, dyn_smem, at::cuda::getCurrentCUDAStream()>>>(
        w_work.data_ptr<float>(),
        y_static_add.data_ptr<float>(),
        inv_s_eff.data_ptr<float>(),
        m_loc_all.data_ptr<float>(),
        d_loc_all.data_ptr<float>(),
        cur_state.data_ptr<int32_t>(),
        tbl_i8.data_ptr<int8_t>(),
        q_step_out.data_ptr<int8_t>(),
        pf_out.data_ptr<int16_t>(),
        next_state_out.data_ptr<int32_t>(),
        static_cast<int>(B),
        static_cast<int>(N),
        static_cast<int>(K),
        static_cast<int>(jb0),
        static_cast<int>(g_step0),
        static_cast<int>(win_len),
        force_zero_end ? 1 : 0,
        static_cast<float>(1.0 / c_rms),
        static_cast<int>(v_width),
        static_cast<int>(l_bits),
        static_cast<int>(f_bits)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {q_step_out, pf_out, next_state_out};
}
"""

_WEIGHTED_CUDA_SOURCE = r"""
__global__ void dl1_weighted_viterbi_kernel(
    const float* __restrict__ blks_y,   // [r_tot, 256]
    const float* __restrict__ d_blks,   // [d_rows, 256], where r_tot == d_rows * rows_per_d
    const int8_t* __restrict__ tbl_i8,  // [n_entries, v_width]
    uint16_t* __restrict__ bp_global,   // [gridDim.x, steps * ns] when steps * ns > 8192, else nullptr
    int16_t* __restrict__ out_pf,       // [r_tot, steps]
    int8_t* __restrict__ out_q,         // [r_tot, 256]
    int64_t r_tot,
    int64_t rows_per_d,
    float inv_crms,
    int v_width,
    int l_bits,
    int f_bits
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int n_threads = static_cast<int>(blockDim.x);
    const int steps = 256 / v_width;
    const int s_bits = l_bits - f_bits;
    const int ns = 1 << s_bits;
    const int nf = 1 << f_bits;
    const int n_entries = 1 << l_bits;
    const int mask_s = ns - 1;
    const int lanes = n_threads / ns;
    const int new_s = tid / lanes;
    const int lane = tid & (lanes - 1);

    __shared__ float s_y[256];
    __shared__ float s_d[256];
    __shared__ float s_dp[2][256];
    __shared__ uint16_t s_bp[8192];
    __shared__ int s_forced;
    extern __shared__ int8_t s_tbl[];

    const int tbl_tot = n_entries * v_width;
    for (int i = tid; i < tbl_tot; i += n_threads) {
        s_tbl[i] = tbl_i8[i];
    }
    __syncthreads();

    const char2* s_tbl2 = reinterpret_cast<const char2*>(s_tbl);
    const char4* s_tbl4 = reinterpret_cast<const char4*>(s_tbl);
    uint16_t* bp = (steps * ns <= 8192)
        ? s_bp
        : (bp_global + static_cast<size_t>(blockIdx.x) * steps * ns);

    const float inv_c2 = inv_crms * inv_crms;
    const float m2_inv_c = -2.0f * inv_crms;

    for (int64_t row = static_cast<int64_t>(blockIdx.x); row < r_tot; row += static_cast<int64_t>(gridDim.x)) {
        const int64_t d_row = (rows_per_d == 1) ? row : (row / rows_per_d);
        for (int i = tid; i < 256; i += n_threads) {
            s_y[i] = blks_y[row * 256 + i];
            s_d[i] = d_blks[d_row * 256 + i];
        }
        if (tid < ns) {
            s_dp[0][tid] = 0.0f;
        }
        __syncthreads();

        for (int p_i = 0; p_i < 2; ++p_i) {
            for (int st = 0; st < steps; ++st) {
                const float* cur_dp = s_dp[st & 1];
                float* nxt_dp = s_dp[(st & 1) ^ 1];
                const int col0 = st * v_width;

                const float d0 = s_d[col0 + 0];
                const float d1 = s_d[col0 + 1];
                const float a0 = d0 * inv_c2;
                const float a1 = d1 * inv_c2;
                const float b0 = d0 * s_y[col0 + 0] * m2_inv_c;
                const float b1 = d1 * s_y[col0 + 1] * m2_inv_c;
                float a2 = 0.0f, a3 = 0.0f, b2 = 0.0f, b3 = 0.0f;
                if (v_width == 4) {
                    const float d2 = s_d[col0 + 2];
                    const float d3 = s_d[col0 + 3];
                    a2 = d2 * inv_c2;
                    a3 = d3 * inv_c2;
                    b2 = d2 * s_y[col0 + 2] * m2_inv_c;
                    b3 = d3 * s_y[col0 + 3] * m2_inv_c;
                }

                float best_v = 1e38f;
                int best_q = 0;
                for (int tail = lane; tail < nf; tail += lanes) {
                    const int q = (new_s << f_bits) | tail;
                    const int ps = q & mask_s;
                    const float dp_ps = cur_dp[ps];
                    if (dp_ps >= 1e29f) {
                        continue;
                    }
                    float cost;
                    if (v_width == 2) {
                        const char2 tv = s_tbl2[q];
                        const float t0 = static_cast<float>(tv.x);
                        const float t1 = static_cast<float>(tv.y);
                        cost = dp_ps + fmaf(t0, fmaf(t0, a0, b0), t1 * fmaf(t1, a1, b1));
                    } else {
                        const char4 tv = s_tbl4[q];
                        const float t0 = static_cast<float>(tv.x);
                        const float t1 = static_cast<float>(tv.y);
                        const float t2 = static_cast<float>(tv.z);
                        const float t3 = static_cast<float>(tv.w);
                        cost = dp_ps + fmaf(t0, fmaf(t0, a0, b0),
                                       fmaf(t1, fmaf(t1, a1, b1),
                                       fmaf(t2, fmaf(t2, a2, b2), t3 * fmaf(t3, a3, b3))));
                    }
                    if (cost < best_v || (cost == best_v && q < best_q)) {
                        best_v = cost;
                        best_q = q;
                    }
                }
                for (int off = lanes >> 1; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
                    const int oq = __shfl_xor_sync(0xFFFFFFFFu, best_q, off);
                    if (ov < best_v || (ov == best_v && oq < best_q)) {
                        best_v = ov;
                        best_q = oq;
                    }
                }
                if (lane == 0) {
                    nxt_dp[new_s] = (best_v >= 1e29f) ? 1e30f : best_v;
                    if (p_i == 1) {
                        bp[st * ns + new_s] = static_cast<uint16_t>(best_q);
                    }
                }
                __syncthreads();
            }

            if (p_i == 0) {
                if (tid == 0) {
                    const float* fin_dp = s_dp[steps & 1];
                    int best_st = 0;
                    float min_dp = fin_dp[0];
                    for (int s = 1; s < ns; ++s) {
                        if (fin_dp[s] < min_dp) {
                            min_dp = fin_dp[s];
                            best_st = s;
                        }
                    }
                    s_forced = best_st;
                }
                __syncthreads();
                if (tid < ns) {
                    s_dp[0][tid] = (tid == s_forced) ? 0.0f : 1e30f;
                }
                __syncthreads();
            }
        }

        if (tid == 0) {
            int cur_s = s_forced;
            for (int st = steps - 1; st >= 0; --st) {
                const int q = static_cast<int>(bp[st * ns + cur_s]);
                const int ps = q & mask_s;
                const int pf = q >> s_bits;
                out_pf[row * static_cast<int64_t>(steps) + static_cast<int64_t>(st)] = static_cast<int16_t>(pf);
                for (int v = 0; v < v_width; ++v) {
                    out_q[row * 256 + st * v_width + v] = s_tbl[q * v_width + v];
                }
                cur_s = ps;
            }
        }
        __syncthreads();
    }
}

std::vector<torch::Tensor> dl1_weighted_viterbi_cuda(
    torch::Tensor blks_y,
    torch::Tensor d_blks,
    torch::Tensor tbl_i8,
    double c_rms,
    int64_t v_width,
    int64_t l_bits,
    int64_t f_bits
) {
    TORCH_CHECK(blks_y.is_cuda() && d_blks.is_cuda() && tbl_i8.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(blks_y.dim() == 2 && blks_y.size(1) == 256, "blks_y must be [R, 256]");
    TORCH_CHECK(d_blks.dim() == 2 && d_blks.size(1) == 256, "d_blks must be [R, 256] or [B, 256]");
    TORCH_CHECK(v_width == 2 || v_width == 4, "v_width must be 2 or 4");
    auto y_c = blks_y.to(torch::kFloat32).contiguous();
    auto d_c = d_blks.to(torch::kFloat32).contiguous();
    auto t_c = tbl_i8.to(torch::kInt8).contiguous();

    const int64_t r_tot = y_c.size(0);
    const int64_t d_rows = d_c.size(0);
    TORCH_CHECK(r_tot == 0 || (d_rows > 0 && (r_tot % d_rows) == 0), "d_blks rows must divide blks_y rows");
    const int64_t rows_per_d = (r_tot == 0) ? 1 : (r_tot / d_rows);

    const int64_t steps = 256 / v_width;
    const int64_t s_bits = l_bits - f_bits;
    TORCH_CHECK(s_bits >= 1 && s_bits <= 8, "unsupported state_bits (must be 1..=8)");
    const int64_t ns = 1LL << s_bits;
    const int64_t n_entries = 1LL << l_bits;
    TORCH_CHECK(n_entries * v_width <= 32768 && ns <= 256, "unsupported DL1 dimensions");

    auto opts_i16 = y_c.options().dtype(torch::kInt16);
    auto opts_i8 = y_c.options().dtype(torch::kInt8);
    auto out_pf = torch::empty({r_tot, steps}, opts_i16);
    auto out_q = torch::empty({r_tot, 256}, opts_i8);
    if (r_tot == 0) {
        return {out_pf, out_q};
    }

    const int threads = (ns <= 8) ? (static_cast<int>(ns) * 32) : 256;
    const int blocks = static_cast<int>(r_tot < 4096 ? r_tot : 4096);
    torch::Tensor bp_global;
    uint16_t* bp_ptr = nullptr;
    if (steps * ns > 8192) {
        bp_global = torch::empty({blocks, steps * ns}, opts_i16);
        bp_ptr = reinterpret_cast<uint16_t*>(bp_global.data_ptr<int16_t>());
    }
    const float inv_crms = static_cast<float>(1.0 / c_rms);
    const size_t dyn_smem = static_cast<size_t>(n_entries) * static_cast<size_t>(v_width);
    if (dyn_smem + WEIGHTED_STATIC_SMEM_PAD > 49152) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            dl1_weighted_viterbi_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(dyn_smem)
        ));
    }

    dl1_weighted_viterbi_kernel<<<static_cast<unsigned int>(blocks), static_cast<unsigned int>(threads), dyn_smem, at::cuda::getCurrentCUDAStream()>>>(
        y_c.data_ptr<float>(),
        d_c.data_ptr<float>(),
        t_c.data_ptr<int8_t>(),
        bp_ptr,
        out_pf.data_ptr<int16_t>(),
        out_q.data_ptr<int8_t>(),
        r_tot,
        rows_per_d,
        inv_crms,
        static_cast<int>(v_width),
        static_cast<int>(l_bits),
        static_cast<int>(f_bits)
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out_pf, out_q};
}
"""


def dl1_weighted_viterbi_cuda(
    blks_y: Any,
    d_blks: Any,
    tbl_i8: Any,
    c_rms: float,
    spec: Any,
) -> Tuple[Any, Any]:
    ext = get_dl1_cuda_ext()
    if ext is None:
        raise RuntimeError("Direct-L1 CUDA extension is not available")
    res = ext.dl1_weighted_viterbi_cuda(
        blks_y.contiguous(),
        d_blks.contiguous(),
        tbl_i8.contiguous(),
        float(c_rms),
        int(spec.v_width),
        int(spec.l_bits),
        int(spec.fresh_bits),
    )
    return res[0], res[1]


_CPP_DECL = r"""
std::vector<torch::Tensor> dl1_rtn_viterbi_cuda(
    torch::Tensor blks,
    torch::Tensor tbl_i8,
    torch::Tensor c_n2,
    double c_rms,
    int64_t v_width,
    int64_t l_bits,
    int64_t f_bits
);

std::vector<torch::Tensor> dl1_ldlq_lookahead_cuda(
    torch::Tensor w_work,
    torch::Tensor y_static_add,
    torch::Tensor inv_s_eff,
    torch::Tensor m_loc_all,
    torch::Tensor d_loc_all,
    torch::Tensor cur_state,
    torch::Tensor tbl_i8,
    double c_rms,
    int64_t jb0,
    int64_t g_step0,
    int64_t win_len,
    bool force_zero_end,
    int64_t v_width,
    int64_t l_bits,
    int64_t f_bits
);

std::vector<torch::Tensor> dl1_weighted_viterbi_cuda(
    torch::Tensor blks_y,
    torch::Tensor d_blks,
    torch::Tensor tbl_i8,
    double c_rms,
    int64_t v_width,
    int64_t l_bits,
    int64_t f_bits
);
"""

_EXT: Optional[Any] = None
_EXT_FAILED: bool = False


def get_dl1_cuda_ext() -> Optional[Any]:
    """Lazily compile and cache the fused Direct-L1 CUDA extension, returning None if unavailable."""
    global _EXT, _EXT_FAILED
    if _EXT is not None:
        return _EXT
    if _EXT_FAILED or os.environ.get("HRNAX_DISABLE_DL1_CUDA", "0") == "1":
        return None
    try:
        import torch
        from torch.utils.cpp_extension import load_inline

        if not torch.cuda.is_available():
            _EXT_FAILED = True
            return None

        _EXT = load_inline(
            name="hrnax_direct_l1_cuda_v4",
            cpp_sources=[_CPP_DECL],
            cuda_sources=[_CUDA_SOURCE + _WEIGHTED_CUDA_SOURCE],
            functions=["dl1_rtn_viterbi_cuda", "dl1_ldlq_lookahead_cuda", "dl1_weighted_viterbi_cuda"],
            with_cuda=True,
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
        return _EXT
    except Exception:
        _EXT_FAILED = True
        traceback.print_exc(file=sys.stderr)
        return None


def dl1_cuda_available() -> bool:
    return get_dl1_cuda_ext() is not None


def dl1_rtn_viterbi_cuda(
    blks: Any,
    tbl_i8: Any,
    c_n2: Any,
    c_rms: float,
    spec: Any,
) -> Tuple[Any, Any]:
    ext = get_dl1_cuda_ext()
    if ext is None:
        raise RuntimeError("Direct-L1 CUDA extension is not available")
    res = ext.dl1_rtn_viterbi_cuda(
        blks.contiguous(),
        tbl_i8.contiguous(),
        c_n2.contiguous(),
        float(c_rms),
        int(spec.v_width),
        int(spec.l_bits),
        int(spec.fresh_bits),
    )
    return res[0], res[1]


def dl1_ldlq_lookahead_cuda(
    w_work: Any,
    y_static_add: Any,
    inv_s_eff: Any,
    m_loc_all: Any,
    d_loc_all: Any,
    cur_state: Any,
    tbl_i8: Any,
    c_rms: float,
    jb0: int,
    g_step0: int,
    win_len: int,
    force_zero_end: bool,
    spec: Any,
) -> Tuple[Any, Any, Any]:
    ext = get_dl1_cuda_ext()
    if ext is None:
        raise RuntimeError("Direct-L1 CUDA extension is not available")
    res = ext.dl1_ldlq_lookahead_cuda(
        w_work.contiguous(),
        y_static_add.contiguous(),
        inv_s_eff.contiguous(),
        m_loc_all.contiguous(),
        d_loc_all.contiguous(),
        cur_state.contiguous(),
        tbl_i8.contiguous(),
        float(c_rms),
        int(jb0),
        int(g_step0),
        int(win_len),
        bool(force_zero_end),
        int(spec.v_width),
        int(spec.l_bits),
        int(spec.fresh_bits),
    )
    return res[0], res[1], res[2]
