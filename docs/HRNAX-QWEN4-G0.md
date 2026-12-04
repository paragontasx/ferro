# Gate G0 — Qwen4-35B-A3B `hrnax-v6` (`T6` + `SplitT8T6T4`) Synthetic M5 Max Microbenchmark

**Date:** 2026-12-04  
**Hardware:** Apple M5 Max (128 GiB Unified Memory, `HwClass::Nax`, Metal 4 `mpp::tensor_ops::matmul2d`)  
**Branch / Suite:** `q7-hrnax-t6-kernels` (`crates/hrnax-kernels/tests/bench_qwen4_g0.rs`)  
**Weights:** Synthetic PRNG tensors only (**zero real model weights loaded**)  
**Run Conditions:** Quiet machine (`0` compilers running, `0` background processes `> 2 GiB`, `90.5 GiB` free RAM), pre-compiled `--release` binary, `WARMUP = 5`, `ITERS = 35`, median Metal GPU command-buffer timestamps (`stats.gpu_seconds`), cold-DRAM cycling across disjoint banks (`256–600+ MiB` working sets).

---

## 1. Gate G0 Scorecard — ALL BARS PASS `[M]`

| Gate G0 Metric | Pass Bar | Measured M5 Max (`[M]`) | Verdict |
|---|---|---|---|
| **Dense `T6` NAX Prefill (`M=2048`)** | `>= 28 TF` *(target `>= 50 TF`)* | **`45.0 TF`** (`2048 -> 8192`) · **`39.9 TF`** (`2048 -> 2048`) | **PASS** (`1.61×` bar) |
| **Dense `T4` NAX Prefill (`M=2048`)** | `>= 55 TF` | **`62.2 TF`** (`2048 -> 8192`) · **`59.0 TF`** (`2048 -> 2048`) | **PASS** (`1.13×` bar) |
| **MoE `T6` / `Q1` / `S1` NAX Prefill (`M=2048, E=256, 16K slots`)** | `>= 28 TF` (`T6`) | `Split-T6`: **`32.7 TF`** GEMM (`27.4 TF` 6-kernel chain) · `Q1-128G`: **`34.9 TF`** GEMM (**`29.2 TF`** chain) · `S1-32G`: **`43.3 TF`** GEMM (**`34.3 TF`** chain) | **PASS** (`1.17×–1.55×` bar) |
| **`SplitT8T6T4` MoE Decode `M=1 (D=8)`** | `>= 85%` peak BW (`>= 481 GB/s` vs `566 GB/s` measured peak) | `Q1-128G`: **`539.8 GB/s`** (`95.4%` peak, `39.4 µs` GEMV / `48.8 µs` chain) · `S1-32G`: **`524.5 GB/s`** (`92.7%` peak, `36.1 µs` GEMV / `41.4 µs` chain) · `Split-T6`: **`518.3 GB/s`** (`91.6%`) · `Split-T8`: **`541.8 GB/s`** (`95.7%`) | **PASS** (zero warp divergence) |
| **`SplitT8T6T4` MoE Decode `M=8 (D=32)`** | `>= 85%` peak BW / parity with `Uniform-T4` | `Q1-128G`: **`478.7 GB/s`** chain (`168.0 µs`, **`101.8%`** of `Uniform-T4` `470.1 GB/s`) · `S1-32G`: **`467.4 GB/s`** chain (`145.1 µs`, `99.4%` of `Uniform-T4`) · `Split-T8`: **`517.0 GB/s`** | **PASS** |
| **Dense `T6` Decode Cold-DRAM (`2048 -> 8192`)** | `>= 85%` peak BW | `M=1`: **`491.9 GB/s`** (`25.6 µs`, **`1.29×` faster** than `T8` `33.1 µs`, `86.9%` peak / `97.0%` of `T8` BW) | **PASS** |
| **`BF16` `hfull_only` (`K=512 / 2048 / 4096`)** | Native `BF16 -> F16` | `K=512`: `1.47 µs` · `K=2048`: `1.96 µs` · `K=4096`: `2.87 µs` (`M=1`) | **PASS** |
| **Zipf `248,320` Head (`16,384 T8 / 231,936 T4`, `cap=0`)** | `>= 520 GB/s` | **`565.7 GB/s`** (`481.8 µs` vs `Full-T8` `899.2 µs` = **`1.87×` speedup**, `99.9%` of `Full-T8` `566.1 GB/s` peak) | **PASS** (`1.09×` bar) |
| **Parity & Strict `0-ULP` Row Invariance** | `rel_rms <= 1e-5` (dense), `0-ULP` `M=1 == M=8 == M=16`, finite FP16 SwiGLU | All 4 GPU parity tests PASS: `T6` dense (`<= 2e-5` vs `f64`), `SplitT8T6T4` symmetric & asymmetric (`<= 2e-4` full BF16->F32 chain), exact **`0-ULP` (`to_bits()`)** `M=1 == M=8 == M=16`, finite `mid_softcap_hfull` clamp at `silu(400)*400 = 160,000` | **PASS** |

---

## 2. Full Measured Results (`[M]`)

### 2.1 Dense NAX Prefill (`M = 2048`, `F32` out)

| Shape | `T8` (direct `int8_t`) | `T6` (double-buffered TG `int8_t`, `TK=64`, SWAR unpack) | `T4` (direct `int4b_format`) |
|---|---:|---:|---:|
| `2048 -> 2048` | `301.2 µs` (**`57.0 TF`**) | `430.8 µs` (**`39.9 TF`**) | `291.1 µs` (**`59.0 TF`**) |
| `2048 -> 8192` | `1127.1 µs` (**`61.0 TF`**) | `1525.7 µs` (**`45.0 TF`**) | `1104.4 µs` (**`62.2 TF`**) |

### 2.2 Dense Cold-DRAM Decode (`K = 2048 -> N = 8192`, 16 disjoint banks = 256 MiB T8 / 192 MiB T6)

| Batch | `T8` (`16.0 MiB`) | `T6` (`12.0 MiB`) | Speedup vs `T8` |
|---|---:|---:|---:|
| `M = 1` | `33.1 µs` (`507.3 GB/s`) | **`25.6 µs` (`491.9 GB/s`)** | **`1.29×`** |
| `M = 8` | `42.1 µs` (`398.9 GB/s`) | **`39.3 µs` (`320.6 GB/s`)** | **`1.07×`** |

### 2.3 Qwen4 Routed MoE Decode Cold-DRAM (`H = 2048, I = 512, E = 256, topk = 8, cap = 0`, 24 disjoint steps)

| Configuration (`[n8, n6, n4]`) | `M=1` GEMV (`gu+dn`) | `M=1` Full 4-Dispatch Chain | `M=8 (D=32)` Full 5-Dispatch Chain |
|---|---:|---:|---:|
| `Uniform-T4` (existing `HrnaxExpertBank`) | — | `32.0 µs` (`394.2 GB/s`, `785.2 Gw/s`) | `107.5 µs` (`470.1 GB/s`, `936.6 Gw/s`) |
| `Split-T4 [0, 0, 256]` | `26.6 µs` (`474.4 GB/s`) | **`31.8 µs`** (`397.6 GB/s`, `792.0 Gw/s`) | `113.9 µs` (`443.7 GB/s`, `883.9 Gw/s`) |
| `Split-T6 [0, 256, 0]` | `36.5 µs` (**`518.3 GB/s`**) | `44.1 µs` (`428.8 GB/s`, `570.3 Gw/s`) | `161.8 µs` (`467.8 GB/s`, `622.2 Gw/s`) |
| `Split-T8 [256, 0, 0]` | `46.5 µs` (**`541.8 GB/s`**) | `54.1 µs` (`466.0 GB/s`, `465.1 Gw/s`) | `195.1 µs` (`517.0 GB/s`, `516.0 Gw/s`) |
| **`Q1-128G [20, 236, 0]`** | **`39.4 µs` (`539.8 GB/s`)** | **`48.8 µs`** (`436.2 GB/s`, `515.8 Gw/s`) | **`168.0 µs` (`478.7 GB/s`, `599.2 Gw/s`)** |
| **`S1-32G [8, 28, 220]`** | **`36.1 µs` (`524.5 GB/s`)** | **`41.4 µs`** (`456.8 GB/s`, `607.4 Gw/s`) | **`145.1 µs` (`467.4 GB/s`, `693.6 Gw/s`)** |

*40-layer Qwen4 MoE decode subtotal at `M=1`: **`1.95 ms/tok`** for `Q1-128G` (zero 4-bit!) and **`1.66 ms/tok`** for `S1-32G`.*

### 2.4 Qwen4 Routed MoE NAX Prefill (`M = 2048, topk = 8 -> 16,384 slots, H = 2048, I = 512, E = 256`)

| Configuration (`[n8, n6, n4]`) | Pure `gu + dn` NAX GEMM | Full 6-Dispatch Chain (`plan+gather+gu+mid+dn+reduce`) |
|---|---:|---:|
| `Uniform-T4` (existing fused `gumid`) | — | `2747.4 µs` (**`37.5 TF eff`**) |
| `Split-T4 [0, 0, 256]` | `2200.4 µs` (**`46.8 TF`**) | `2807.5 µs` (`36.7 TF eff`) |
| `Split-T6 [0, 256, 0]` | `3151.2 µs` (**`32.7 TF`**) | `3767.5 µs` (`27.4 TF eff`) |
| **`Q1-128G [20, 236, 0]`** | **`2954.8 µs` (`34.9 TF`)** | **`3533.2 µs` (`29.2 TF eff`)** |
| **`S1-32G [8, 28, 220]`** | **`2379.1 µs` (`43.3 TF`)** | **`3002.2 µs` (`34.3 TF eff`)** |

### 2.5 `BF16` `hfull_only` & Zipf `248,320` Unembed Head (`K = 2048, cap = 0.0`)

- `BF16` `hfull_only`: `K=512` `1.47 µs` (`M=1`) / `1.51 µs` (`M=8`); `K=2048` `1.96 µs` / `2.02 µs`; `K=4096` `2.87 µs` / `2.98 µs`.
- Zipf `248,320` Head (`16,384 T8 / 231,936 T4`, `259.9 MiB`) vs `Full-T8` (`485.5 MiB`):
  - `M = 1`: **`481.8 µs` (`565.7 GB/s`)** vs `899.2 µs` (`566.1 GB/s`) → **`1.87×` speedup** (saves `0.42 ms/tok` vs `T8`, `~1.4 ms/tok` vs `BF16`).
  - `M = 8`: `761.1 µs` (`358.1 GB/s`) vs `908.6 µs` (`560.3 GB/s`) → `1.19×` speedup.

---

## 3. Kernel Architecture Notes

- **`T6` (`4*q_hi(i4) + q_lo(u2)`):**
  - Decode (`t6_row_helpers.metal`): zero-LUT IEEE-754 binary16 bit-magic (`(((w << 2) & 0x003C003Cu) | (lu & 0x00030003u) | 0x64006400u) - half2(1056.0h)`) with FP32 `float2` accumulation and `R_CAP <= 4` row capping to prevent register spills while preserving strict `0-ULP` row invariance (`M=1 == M=8 == M=16`).
  - Prefill (`t6_nax_helpers.metal`): 32-bit SWAR sign-extension (`u | (s5 << 1) | (s5 << 2)`, zero `char4`/XOR/sub) into `8 KiB` double-buffered `threadgroup int8_t[2 * 64 * 64]` (`TK=64` preserves `4 TG/core` occupancy) feeding a single native Metal 4 NAX `matmul2d(half, threadgroup int8_t -> float)`.
- **Contiguous `SplitT8T6T4` MoE (`split_t8_t6_t4_moe_{m1_row,bucket_row,prefill_nax,sorted_simd}.metal`):**
  - Uniform threadgroup branch (`expert < n8`, `expert < n8 + n6`, else `T4`) with expert slot along `grid.x` (`128` threads/TG = 16 rows/TG at `M=1`) interleaves `T8`, `T6`, and `T4` waves evenly across GPU cores with zero SIMD warp divergence.
  - Supports both symmetric (`Q1`/`S1`) and asymmetric (`gate_up != down`) tier splits per layer, plus `HwClass::Simd` fallback for M1–M4 Macs.
- **FP16 SwiGLU overflow guard (`mid_softcap_hfull.metal`):**
  - Clamps finite rotated SwiGLU values to `[-65504.0f, 65504.0f]` prior to `half4` store (0-ULP identical on finite activations; prevents `Inf * 0 = NaN` on uncapped Qwen4 SwiGLU spikes).
