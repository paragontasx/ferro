# Gate C0 — Native CPTC-NAX (`C2` / `C3` / `C4`) M5 Max Silicon Results

**Date:** 2026-12-05  
**Machine:** Apple M5 Max (`applegpu_g17s`, `40` cores, `128 GiB`, `614.4 GB/s` spec, `HwClass::Nax`, macOS `27.2.1`)  
**Worktree / Branch:** `../hive-exl3-cptc-c0` (`cptc-c0`)  
**Raw log:** `~/hive-exl3-data/runs/2026-12-05-cptc-c0-gate.txt`  
**Weights:** Synthetic PRNG bitstreams only (**zero real weights loaded**)  
**Guard:** Pre/post quiet (`~92 GiB` available, `0` compilers, `36.24 GiB` Qwen4 unloaded; idle `ferro` `4.21 GiB` + `Google` `2.86 GiB`; same-run `T8` hit `518.1 GB/s` decode and `60.84 TF` prefill, `T4` `60.80 TF` prefill).

---

## 1. Strict Gate C0 Scorecard (No Bars Relaxed)

| # | Metric (`2048 -> 8192`, `WARMUP=5`, `ITERS=35`) | Bar | Measured M5 Max (`[M]`) | Verdict |
|---|---|---:|---:|---|
| **C0-1** | `C4` Decode `M=1` (`const_f16`) | `>= 500 GB/s` | **`412.8 GB/s`** (`823.9 Gw/s`, `20.36 µs`) | **MISSED** |
| **C0-2** | `C3` Decode `M=1` (`const_f16`) | `>= 500 GB/s` | **`316.8 GB/s`** (`842.5 Gw/s`, `19.91 µs`) | **MISSED** |
| **C0-3** | `C2` Decode `M=1` (`const_f16`) | `>= 450 GB/s` | **`216.3 GB/s`** (`861.6 Gw/s`, `19.47 µs`) | **MISSED** |
| **C0-4** | `C3`/`C4` Streaming `TG-NAX` Prefill (`64×32×64`) | `>= 45.0 TF` | `C3` **`44.47 TF`** · `C4` **`44.85 TF`** *(C2 `45.03 TF`, T6 `46.07 TF`)* | **MISSED** |
| **C0-5** | `C3`/`C4` Decode-Once + Direct `int8_t` NAX (`M=2048`) | `>= 55.0 TF` | `C2` **`59.45 TF`** · `C3` **`59.19 TF`** · `C4` **`58.88 TF`** *(T8 `60.84 TF`)* | **PASS** |
| **C0-6** | Correctness & Strict `0-ULP` Row Invariance | `<= 1e-4`, `0-ULP` | All 4 GPU tests PASS (`<= 1e-5`, exact `0-ULP` `M=1==7==8==16` & LUT `0..3`) | **PASS** |

**Kill-switch verdict:** **HOLD / DO NOT INTEGRATE INTO `hive-exl3` FOR `>= 4 bpw` SPEED.** Native CPTC-NAX solves **prefill** (`59.2 TF` dense = `97%` of native `T8`, `44.8 TF` streaming MoE = `97%` of `T6`), but **decode hits an irreducible `~860–895 Gw/s` M5 Max ALU ceiling** shared by every multiplicative trellis decoder.

---

## 2. Hard Silicon Laws Proved by Gate C0 + Run-2 Ceiling Probe

### 2.1 The `~895 Gw/s` Multiplicative Trellis Wall on M5 Max (`M=1`, `K=2048 -> N=8192`)
| Decoder Variant (`16.78M` weights, 16 cold-DRAM banks) | GPU `µs` | `GB/s` | **`Gw/s`** | Lesson |
|---|---:|---:|---:|---|
| Run-2 `V4 C2` (1-mul `K32`, **NO LUT**, `uint32`, `half4` FMA) | `18.74` | `224.6` | **`895.0`** | **Absolute 1-mul floor on M5 Max** |
| Track-A `MCG`-style (1-mul + mask/xor + `half2` add, NO LUT) | `18.76` | `448.1` | **`894.4`** | Matches `V4` to `0.02 µs`! |
| `CPTC C2` (`const_f16` 128B L1 LUT + 2-mul + `float4` FMA) | `19.47` | `216.3` | **`861.6`** | Within `3.7%` of no-LUT floor! |
| `CPTC C3` (`const_f16` 128B L1 LUT + 2-mul + `float4` FMA) | `19.91` | `316.8` | **`842.5`** | Same wall-clock as `C2` & `C4` |
| `CPTC C4` (`const_f16` 128B L1 LUT + 2-mul + `float4` FMA) | `20.36` | `412.8` | **`823.9`** | `71%` of `580 GB/s` practical BW |
| Track-A `SWAR-32b + FMA` (`mul1`-like baseline) | `21.44` | `392.0` | **`782.5`** | `12.5%` slower than `MCG` |
| `CPTC C2/C3/C4` (`const_i8` / `tg_i8` 64B LUT) | `22.9–23.9` | — | **`701–733`** | `int8 -> float` cast costs `-15%` vs `const_f16` |
| Track-A `AGX-16b uchar4 + deferred` | `27.91` | `301.1` | **`601.0`** | **Falsified:** slower than 32-bit SWAR |
| `CPTC C2/C3/C4` (`simd_shuffle` 32-lane register LUT) | `51.9–52.5` | — | **`320–323`** | **Falsified:** `2.7×` slower on M5 AGX |

### 2.2 Prefill & Native Metal 4 FP8 Ceiling (`M=2048`, `2048 -> 8192`, `68.72 GFLOPs`)
| Kernel | GPU `µs` | **`TFLOPs`** | Notes |
|---|---:|---:|---|
| **Direct `half × metal_fp8_e4m3_format` NAX** | **`1,104.2`** | **`62.24 TF`** | **Fastest format measured** — proves EXLR8 prefill can hit `~59–60 TF`! |
| Baseline `T8` direct `int8_t` NAX | `1,129.5` | `60.84 TF` | Reference |
| Baseline `T4` direct `int4b_format` NAX | `1,130.2` | `60.80 TF` | Reference |
| **`C2` Decode-Once (`21.9 µs`) + direct `int8_t` NAX** | `1,155.9` | **`59.45 TF`** | **`97.7%` of native `T8`** |
| **`C3` Decode-Once (`23.1 µs`) + direct `int8_t` NAX** | `1,161.0` | **`59.19 TF`** | **`97.3%` of native `T8`** |
| **`C4` Decode-Once (`24.6 µs`) + direct `int8_t` NAX** | `1,167.2` | **`58.88 TF`** | **`96.8%` of native `T8`** |
| Baseline `T6` `TG-int8` NAX | `1,491.7` | `46.07 TF` | Reference |
| `C2 / C3 / C4` Streaming `TG-int8` NAX (`64×32×64`) | `1,526–1,545` | **`44.5–45.0 TF`** | `97%` of `T6`, `+25%` over EXL3/TFP6 (`36 TF`) |
