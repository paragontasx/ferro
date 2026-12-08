"""Clean-room fused CUDA kernels for Direct-L1 circular Viterbi (RTN & Streaming Lookahead LDLQ).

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

__device__ __forceinline__ float tbl_val_f(
    const int8_t* __restrict__ s_tbl,
    int q,
    int v_width,
    int a,
    float inv_c_rms
) {
    return static_cast<float>(s_tbl[q * v_width + a]) * inv_c_rms;
}

__global__ void dl1_rtn_viterbi_kernel(
    const float* __restrict__ blks,     // [R, 256]
    const int8_t* __restrict__ tbl_i8,  // [n_entries, v_width]
    const float* __restrict__ c_n2,     // [n_entries]
    int16_t* __restrict__ pf_out,       // [R, steps]
    int8_t* __restrict__ q_out,         // [R, 256]
    int16_t* __restrict__ bp_global,    // [gridDim.x, steps * n_states] when n_states > 64, else nullptr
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

    extern __shared__ uint8_t smem[];
    float* s_cn2 = reinterpret_cast<float*>(smem);
    int8_t* s_tbl = reinterpret_cast<int8_t*>(smem + static_cast<size_t>(n_entries) * sizeof(float));
    __shared__ float s_dp[256];
    __shared__ float s_ndp[256];
    __shared__ float s_rval[8];
    __shared__ int s_ridx[8];
    __shared__ uint16_t s_bp[8192];
    __shared__ int s_forced_end;

    const int tid = threadIdx.x;
    for (int i = tid; i < n_entries * v_width; i += 256) {
        s_tbl[i] = tbl_i8[i];
    }
    for (int i = tid; i < n_entries; i += 256) {
        s_cn2[i] = c_n2[i];
    }
    __syncthreads();

    uint16_t* bp = (steps * n_states <= 8192)
        ? s_bp
        : (reinterpret_cast<uint16_t*>(bp_global) + static_cast<size_t>(blockIdx.x) * steps * n_states);

    const float m2_inv_c = -2.0f * inv_c_rms;

    for (int r = blockIdx.x; r < R; r += gridDim.x) {
        const float* blk_row = blks + static_cast<size_t>(r) * 256;

        for (int pass_i = 0; pass_i < 2; ++pass_i) {
            if (tid < n_states) {
                if (pass_i == 0) {
                    s_dp[tid] = 0.0f;
                } else {
                    s_dp[tid] = (tid == s_forced_end) ? 0.0f : 1e15f;
                }
            }
            __syncthreads();

            for (int st = 0; st < steps; ++st) {
                float xm0 = blk_row[st * v_width + 0] * m2_inv_c;
                float xm1 = blk_row[st * v_width + 1] * m2_inv_c;
                float xm2 = (v_width == 4) ? (blk_row[st * v_width + 2] * m2_inv_c) : 0.0f;
                float xm3 = (v_width == 4) ? (blk_row[st * v_width + 3] * m2_inv_c) : 0.0f;

                if (f_bits >= s_bits) {
                    const int tpn = 256 / n_states;
                    const int ns = tid / tpn;
                    const int lg = tid % tpn;
                    const int lo_bits = f_bits - s_bits;

                    float best_v = 1e30f;
                    int best_i = 0;
                    for (int idx = lg; idx < n_fresh; idx += tpn) {
                        const int q = (ns << f_bits) | idx;
                        const int ps = idx & (n_states - 1);
                        const int tb = q * v_width;
                        float c = s_cn2[q]
                            + xm0 * static_cast<float>(s_tbl[tb + 0])
                            + xm1 * static_cast<float>(s_tbl[tb + 1]);
                        if (v_width == 4) {
                            c += xm2 * static_cast<float>(s_tbl[tb + 2])
                               + xm3 * static_cast<float>(s_tbl[tb + 3]);
                        }
                        const float cand = c + s_dp[ps];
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
                        s_ndp[ns] = best_v;
                        bp[st * n_states + ns] = static_cast<uint16_t>((pf << s_bits) | ps);
                    }
                } else {
                    const int ns = tid;
                    const int rem = s_bits - f_bits;
                    const int hi_ps = ns & ((1 << rem) - 1);
                    const int pf = ns >> rem;

                    float best_v = 1e30f;
                    int best_lo = 0;
                    for (int lo_ps = 0; lo_ps < n_fresh; ++lo_ps) {
                        const int q = (ns << f_bits) | lo_ps;
                        const int ps = (hi_ps << f_bits) | lo_ps;
                        const int tb = q * v_width;
                        float c = s_cn2[q]
                            + xm0 * static_cast<float>(s_tbl[tb + 0])
                            + xm1 * static_cast<float>(s_tbl[tb + 1]);
                        if (v_width == 4) {
                            c += xm2 * static_cast<float>(s_tbl[tb + 2])
                               + xm3 * static_cast<float>(s_tbl[tb + 3]);
                        }
                        const float cand = c + s_dp[ps];
                        if (cand < best_v || (cand == best_v && lo_ps < best_lo)) {
                            best_v = cand;
                            best_lo = lo_ps;
                        }
                    }
                    const int ps = (hi_ps << f_bits) | best_lo;
                    s_ndp[ns] = best_v;
                    bp[st * n_states + ns] = static_cast<uint16_t>((pf << s_bits) | ps);
                }

                __syncthreads();
                if (tid < n_states) {
                    s_dp[tid] = s_ndp[tid];
                }
                __syncthreads();
            }

            if (pass_i == 0) {
                if (tid == 0) {
                    float bv = s_dp[0];
                    int bi = 0;
                    for (int s = 1; s < n_states; ++s) {
                        if (s_dp[s] < bv) {
                            bv = s_dp[s];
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
    __shared__ float s_dp[256];
    __shared__ float s_ndp[256];
    __shared__ float s_rval[8];
    __shared__ int s_ridx[8];
    __shared__ uint16_t s_bp[4096]; // supports win_len <= 16, n_states <= 256
    __shared__ float s_y[4];
    __shared__ float s_d[4];
    __shared__ float s_m[16];

    const int tid = threadIdx.x;
    for (int i = tid; i < n_entries * v_width; i += 256) {
        s_tbl[i] = tbl_i8[i];
    }
    __syncthreads();

    for (int r = blockIdx.x; r < r_tot; r += gridDim.x) {
        const int b = r / N;
        const int n = r % N;
        const float inv_s = inv_s_eff[r];
        const int cs = cur_state[r];

        if (tid < n_states) {
            s_dp[tid] = (tid == cs) ? 0.0f : 1e15f;
        }
        __syncthreads();

        for (int w_i = 0; w_i < win_len; ++w_i) {
            const int g_step = g_step0 + w_i;
            const int jb = jb0 + w_i * v_width;

            if (tid < v_width) {
                const size_t ys_idx = (((static_cast<size_t>(g_step) * B + b) * N + n) * v_width) + tid;
                const size_t ww_idx = static_cast<size_t>(r) * K + jb + tid;
                s_y[tid] = (w_work[ww_idx] + y_static_add[ys_idx]) * inv_s;
                s_d[tid] = d_loc_all[(static_cast<size_t>(g_step) * B + b) * v_width + tid];
            }
            if (tid < v_width * v_width) {
                s_m[tid] = m_loc_all[(static_cast<size_t>(g_step) * B + b) * v_width * v_width + tid];
            }
            __syncthreads();

            const float y0 = s_y[0];
            const float y1 = s_y[1];
            const float d0 = s_d[0];
            const float d1 = s_d[1];
            const float m00 = s_m[0], m01 = s_m[1];
            const float m10 = s_m[v_width], m11 = s_m[v_width + 1];

            if (f_bits >= s_bits) {
                const int tpn = 256 / n_states;
                const int ns = tid / tpn;
                const int lg = tid % tpn;
                const int lo_bits = f_bits - s_bits;

                float best_v = 1e30f;
                int best_i = 0;
                for (int idx = lg; idx < n_fresh; idx += tpn) {
                    const int q = (ns << f_bits) | idx;
                    const int ps = idx & (n_states - 1);
                    const int tb = q * v_width;
                    float c = 0.0f;
                    if (v_width == 2) {
                        const float u0 = static_cast<float>(s_tbl[tb + 0]) * inv_c_rms;
                        const float u1 = static_cast<float>(s_tbl[tb + 1]) * inv_c_rms;
                        const float ce0 = u0 * m00 + u1 * m10;
                        const float ce1 = u0 * m01 + u1 * m11;
                        c = d0 * ce0 * (ce0 - 2.0f * y0) + d1 * ce1 * (ce1 - 2.0f * y1);
                    } else {
                        const float u0 = static_cast<float>(s_tbl[tb + 0]) * inv_c_rms;
                        const float u1 = static_cast<float>(s_tbl[tb + 1]) * inv_c_rms;
                        const float u2 = static_cast<float>(s_tbl[tb + 2]) * inv_c_rms;
                        const float u3 = static_cast<float>(s_tbl[tb + 3]) * inv_c_rms;
                        for (int j = 0; j < 4; ++j) {
                            const float cej = u0 * s_m[0 * 4 + j] + u1 * s_m[1 * 4 + j]
                                            + u2 * s_m[2 * 4 + j] + u3 * s_m[3 * 4 + j];
                            c += s_d[j] * cej * (cej - 2.0f * s_y[j]);
                        }
                    }
                    const float cand = c + s_dp[ps];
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
                    s_ndp[ns] = best_v;
                    s_bp[w_i * n_states + ns] = static_cast<uint16_t>((pf << s_bits) | ps);
                }
            } else {
                const int ns = tid;
                const int rem = s_bits - f_bits;
                const int hi_ps = ns & ((1 << rem) - 1);
                const int pf = ns >> rem;

                float best_v = 1e30f;
                int best_lo = 0;
                for (int lo_ps = 0; lo_ps < n_fresh; ++lo_ps) {
                    const int q = (ns << f_bits) | lo_ps;
                    const int ps = (hi_ps << f_bits) | lo_ps;
                    const int tb = q * v_width;
                    float c = 0.0f;
                    if (v_width == 2) {
                        const float u0 = static_cast<float>(s_tbl[tb + 0]) * inv_c_rms;
                        const float u1 = static_cast<float>(s_tbl[tb + 1]) * inv_c_rms;
                        const float ce0 = u0 * m00 + u1 * m10;
                        const float ce1 = u0 * m01 + u1 * m11;
                        c = d0 * ce0 * (ce0 - 2.0f * y0) + d1 * ce1 * (ce1 - 2.0f * y1);
                    } else {
                        const float u0 = static_cast<float>(s_tbl[tb + 0]) * inv_c_rms;
                        const float u1 = static_cast<float>(s_tbl[tb + 1]) * inv_c_rms;
                        const float u2 = static_cast<float>(s_tbl[tb + 2]) * inv_c_rms;
                        const float u3 = static_cast<float>(s_tbl[tb + 3]) * inv_c_rms;
                        for (int j = 0; j < 4; ++j) {
                            const float cej = u0 * s_m[0 * 4 + j] + u1 * s_m[1 * 4 + j]
                                            + u2 * s_m[2 * 4 + j] + u3 * s_m[3 * 4 + j];
                            c += s_d[j] * cej * (cej - 2.0f * s_y[j]);
                        }
                    }
                    const float cand = c + s_dp[ps];
                    if (cand < best_v || (cand == best_v && lo_ps < best_lo)) {
                        best_v = cand;
                        best_lo = lo_ps;
                    }
                }
                const int ps = (hi_ps << f_bits) | best_lo;
                s_ndp[ns] = best_v;
                s_bp[w_i * n_states + ns] = static_cast<uint16_t>((pf << s_bits) | ps);
            }

            __syncthreads();
            if (tid < n_states) {
                s_dp[tid] = s_ndp[tid];
            }
            __syncthreads();
        }

        if (tid == 0) {
            int st_cur = 0;
            if (!force_zero_end) {
                float bv = s_dp[0];
                for (int s = 1; s < n_states; ++s) {
                    if (s_dp[s] < bv) {
                        bv = s_dp[s];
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
    const int64_t R = blks.size(0);
    const int64_t steps = 256 / v_width;
    const int64_t s_bits = l_bits - f_bits;
    const int64_t n_states = 1LL << s_bits;
    const int64_t n_entries = 1LL << l_bits;

    auto pf_out = torch::empty({R, steps}, blks.options().dtype(torch::kInt16));
    auto q_out = torch::empty({R, 256}, blks.options().dtype(torch::kInt8));
    if (R == 0) {
        return {pf_out, q_out};
    }

    const int blocks = static_cast<int>(R < 4096 ? R : 4096);
    torch::Tensor bp_global;
    int16_t* bp_ptr = nullptr;
    if (steps * n_states > 8192) {
        bp_global = torch::empty({blocks, steps * n_states}, blks.options().dtype(torch::kInt16));
        bp_ptr = bp_global.data_ptr<int16_t>();
    }

    const size_t dyn_smem = static_cast<size_t>(n_entries) * sizeof(float)
                          + static_cast<size_t>(n_entries) * static_cast<size_t>(v_width);
    if (dyn_smem > 49152) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(
            dl1_rtn_viterbi_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(dyn_smem)
        ));
    }

    dl1_rtn_viterbi_kernel<<<blocks, 256, dyn_smem, at::cuda::getCurrentCUDAStream()>>>(
        blks.data_ptr<float>(),
        tbl_i8.data_ptr<int8_t>(),
        c_n2.data_ptr<float>(),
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
    const float* __restrict__ blks_y,
    const float* __restrict__ d_blks,
    const int8_t* __restrict__ tbl_i8,
    int16_t* __restrict__ bp_ps,
    int16_t* __restrict__ bp_pf,
    int16_t* __restrict__ out_pf,
    int8_t* __restrict__ out_q,
    int64_t r_tot,
    float inv_crms,
    int v_width,
    int l_bits,
    int f_bits
) {
    const int64_t row = (int64_t)blockIdx.x;
    if (row >= r_tot) return;

    const int tid = (int)threadIdx.x;
    const int steps = 256 / v_width;
    const int s_bits = l_bits - f_bits;
    const int ns = 1 << s_bits;
    const int nf = 1 << f_bits;
    const int n_entries = 1 << l_bits;
    const int mask_s = ns - 1;
    const int lanes = (int)blockDim.x / ns;
    const int new_s = tid / lanes;
    const int lane = tid & (lanes - 1);

    __shared__ float s_y[256];
    __shared__ float s_d[256];
    __shared__ float s_dp[256];
    __shared__ float s_dp_next[256];
    extern __shared__ int8_t s_tbl[];
    __shared__ int s_forced;

    for (int i = tid; i < 256; i += (int)blockDim.x) {
        s_y[i] = blks_y[row * 256 + i];
        s_d[i] = d_blks[row * 256 + i];
    }
    const int tbl_tot = n_entries * v_width;
    for (int i = tid; i < tbl_tot; i += (int)blockDim.x) {
        s_tbl[i] = tbl_i8[i];
    }
    if (tid < ns) {
        s_dp[tid] = 0.0f;
    }
    __syncthreads();

    for (int p_i = 0; p_i < 2; ++p_i) {
        for (int st = 0; st < steps; ++st) {
            const int col0 = st * v_width;
            float best_v = 1e38f;
            int best_q = 0;
            for (int tail = lane; tail < nf; tail += lanes) {
                const int q = (new_s << f_bits) | tail;
                const int ps = q & mask_s;
                float cost = s_dp[ps];
                const int8_t* tv = s_tbl + q * v_width;
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    if (v < v_width) {
                        const float u = ((float)tv[v]) * inv_crms;
                        const float dv = s_d[col0 + v];
                        const float yv = s_y[col0 + v];
                        cost += dv * (u * u - 2.0f * u * yv);
                    }
                }
                if (cost < best_v) {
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
                s_dp_next[new_s] = best_v;
                if (p_i == 1) {
                    const int64_t bidx = ((row * (int64_t)steps + (int64_t)st) * (int64_t)ns) + (int64_t)new_s;
                    bp_ps[bidx] = (int16_t)(best_q & mask_s);
                    bp_pf[bidx] = (int16_t)(best_q >> s_bits);
                }
            }
            __syncthreads();
            if (tid < ns) {
                s_dp[tid] = s_dp_next[tid];
            }
            __syncthreads();
        }
        if (p_i == 0) {
            if (tid == 0) {
                int best_st = 0;
                float min_dp = s_dp[0];
                for (int s = 1; s < ns; ++s) {
                    if (s_dp[s] < min_dp) {
                        min_dp = s_dp[s];
                        best_st = s;
                    }
                }
                s_forced = best_st;
            }
            __syncthreads();
            if (tid < ns) {
                s_dp[tid] = (tid == s_forced) ? 0.0f : 1e9f;
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        int cur_s = s_forced;
        for (int st = steps - 1; st >= 0; --st) {
            const int64_t bidx = ((row * (int64_t)steps + (int64_t)st) * (int64_t)ns) + (int64_t)cur_s;
            const int16_t ps = bp_ps[bidx];
            const int16_t pf = bp_pf[bidx];
            out_pf[row * (int64_t)steps + (int64_t)st] = pf;
            const int q = (((int)pf) << s_bits) | ((int)ps);
            for (int v = 0; v < v_width; ++v) {
                out_q[row * 256 + st * v_width + v] = s_tbl[q * v_width + v];
            }
            cur_s = (int)ps;
        }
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
    TORCH_CHECK(d_blks.sizes() == blks_y.sizes(), "d_blks must match blks_y shape");
    auto y_c = blks_y.to(torch::kFloat32).contiguous();
    auto d_c = d_blks.to(torch::kFloat32).contiguous();
    auto t_c = tbl_i8.to(torch::kInt8).contiguous();

    const int64_t r_tot = y_c.size(0);
    const int64_t steps = 256 / v_width;
    const int64_t s_bits = l_bits - f_bits;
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

    const int threads = (ns <= 8) ? ((int)ns * 32) : 256;
    const int64_t chunk_r = 8192;
    auto bp_ps = torch::empty({std::min(chunk_r, r_tot), steps, ns}, opts_i16);
    auto bp_pf = torch::empty({std::min(chunk_r, r_tot), steps, ns}, opts_i16);
    const float inv_crms = (float)(1.0 / c_rms);
    const size_t dyn_smem = static_cast<size_t>(n_entries) * static_cast<size_t>(v_width);
    auto stream = at::cuda::getCurrentCUDAStream();

    for (int64_t r0 = 0; r0 < r_tot; r0 += chunk_r) {
        const int64_t rc = std::min(chunk_r, r_tot - r0);
        dl1_weighted_viterbi_kernel<<<(unsigned int)rc, (unsigned int)threads, dyn_smem, stream>>>(
            y_c.data_ptr<float>() + r0 * 256,
            d_c.data_ptr<float>() + r0 * 256,
            t_c.data_ptr<int8_t>(),
            bp_ps.data_ptr<int16_t>(),
            bp_pf.data_ptr<int16_t>(),
            out_pf.data_ptr<int16_t>() + r0 * steps,
            out_q.data_ptr<int8_t>() + r0 * 256,
            rc,
            inv_crms,
            (int)v_width,
            (int)l_bits,
            (int)f_bits
        );
    }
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
            name="hrnax_direct_l1_cuda_v3",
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
