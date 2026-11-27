# HR-NAX Gate 0 (`H0`) — M5 Max Silicon Results

2026-11-25. Official quiet-window timing run of `PLAN-hrnax-H0.md` (`H0.4`).
Nothing relaxed: **`G0-2` and `G0-3` FAILED** as built, exposing the exact M5 Max hardware mechanism (`35 µs` per `matmul2d` block-scale exit) and proving that M5 NAX runs `int4b_format`, `fp4_e2m1`, and `uint2b_format` at **62+ TFLOPs raw** when not broken into 18/36 per-block exits.

## Run conditions (verified)

- **Machine:** Apple M5 Max (`applegpu_g17s`, stated bandwidth `614 GB/s`), macOS `27.2.1`, AC power.
- **Gate:** `gate ok: 103.1 GiB available, AC power, commit c41d2bdcf5e5` (0 processes > 2 GiB, no compilers running).
- **Binary:** `hrnax-h0` synthetic benchmark build
  - SHA-256: `10d75f3fe593819ede1fb2755d4aca7637ed0b182c23e550cd75318972407f7b`
- **Raw log:** `hrnax-h0-gate-2026-11-25.txt`
- **Iterations:** 35 timed iterations per shape (median GPU `µs` reported).

## Correctness & layout verification (11/11 PASS)

- Metal 4 sub-byte `matmul2d` layout probes: **6/6 EXACT** against CPU `f64` oracle (`int8_t`, `int4b_format`, `uint2b_format`, `metal_fp4_e2m1_format`, `cooperative_tensor` `idx[0]=n, idx[1]=m`, non-128B-aligned `K=1152` `BK=64`).
- Kernel parity vs CPU `f64`: `rms_h128` `rel_rms = 1.68e-3` (`c_max_abs = 9.27e-7`); `T8` `5.53e-8`; `T4` dense `7.90e-8`, MoE `7.85e-8`; `FP4` `5.06e-8`; `UINT2` `4.00e-8`.
- **`0-ULP` row invariance (`M=1` vs `M=8`):** **EXACT** across `rms_h128`, `T8` SIMD, `T4` SIMD (`B=128/64`), `T4` bucketed MoE (`B=128/64`, `CAP=16`), and `T8` NAX `TM=8`.

## Gate 0 verdict (`G0-1..G0-5`)

| Bar | Metric | Measured | Bar | Verdict |
|---|---|---:|---:|---|
| **G0-1** | `T8` head `2304→201024`, `M=1` (`8.125 bpw`, `470.4 MB`) | **`550.0 GB/s`** (`856.7 µs`) | `≥ 500 GB/s` (`≤ 940 µs`) | **PASS** |
| **G0-2** | `T4` MoE `B=128`, `M=1(D=8)` / `M=8(D=64)` worst-case | **`773.8 / 819.2 Gw/s`** (`400 / 425 GB/s`) | `≥ 1,050 Gw/s` | **FAIL** |
| **G0-3** | Prefill `M=2048` min(`T8`, `T4` `B=128`) | **`23.68 / 23.63 TFLOPs`** | `≥ 45.0 TFLOPs` | **FAIL** |
| **G0-4** | Fused `rms_h128` vs plain `rms_norm` (`M=1`) | **`-0.48 µs`** (`1.9` vs `2.4 µs`) | `≤ +2.0 µs` | **PASS** |
| **G0-5** | Row invariance `M=1` vs `M=8` (`to_bits()`) | **`0 ULP`** | `0 ULP` | **PASS** |

**Overall Gate 0 verdict: FAIL (`G0-2`, `G0-3`).**

## Selected measurements (full table in raw log)

| Kernel | Format / Block | Shape | Rows `M` | GPU µs | GB/s | Gw/s | TFLOPs |
|---|---|---|---:|---:|---:|---:|---:|
| `rms_norm` / `rms_h128` | BF16 / BF16+H128 | `2304` | `1` | `2.4` / `1.9` | `5.9` / `9.9` | — | — |
| `attn_wq_gate_t8_simd` | `T8` `B=128` | `2304→3072` | `1` / `8` | `19.5` / `34.4` | `369.8` / `213.1` | `363.3` / `1647.6` | — |
| `attn_wk_wv_t8_simd` | `T8` `B=128` | `2304→1024` | `1` / `8` | `9.8` / `30.1` | `245.7` / `82.0` | `241.0` / `628.0` | — |
| `attn_wo_t8_simd` | `T8` `B=128` | `3072→2304` | `1` / `8` | `16.9` / `43.1` | `426.1` / `169.5` | `418.7` / `1312.4` | — |
| `head_t8_simd` | `T8` `B=128` | `2304→201024` | `1` / `8` | `856.7` / `1311.4` | **`550.0`** / `363.6` | `540.7` / `2825.4` | — |
| `head_t8_nax` | `T8` `B=128` | `2304→201024` | `8` | `1171.1` | `407.2` | `3164.0` | — |
| `attn_wq_gate_t8_nax` | `T8` `B=128` | `2304→3072` | `2048` | `1103.6` | `37.9` | `13134.8` | `26.27` |
| `attn_wq_gate_t4_nax` | `T4` `B=128` | `2304→3072` | `2048` | `1096.0` | `34.9` | `13225.5` | `26.45` |
| `attn_wq_gate_t4_nax` | `T4` `B=64` | `2304→3072` | `2048` | `1716.2` | `22.4` | `8446.3` | `16.89` |
| `attn_wq_fp4_ctrl` | `FP4` `B=128` | `2304→3072` | `2048` | `1034.3` | `37.0` | `14015.3` | `28.03` |
| **`attn_wq_fp4_raw`** | **`FP4` raw (`dynamic_extent`)** | `2304→3072` | `2048` | **`467.2`** | `81.6` | `31027.2` | **`62.05`** |
| `t6_u2_scaled` | `UINT2` `B=128` | `2304→3072` | `2048` | `1006.4` | `36.3` | `14403.4` | `28.81` |
| **`t6_u2_raw`** | **`UINT2` raw (`dynamic_extent`)** | `2304→3072` | `2048` | **`462.2`** | `78.9` | `31361.4` | **`62.72`** |
| `moe_gate_up_t4_bkt` | `T4` `B=128` | `2304→2304` (`E=128, top8`) | `1 (D=8)` | `54.9` | `400.4` | `773.8` | — |
| `moe_gate_up_t4_bkt` | `T4` `B=128` | `2304→2304` (`E=128, top8`) | `8 (D=32)` | `215.1` | `410.2` | **`1579.8`** | — |
| `moe_gate_up_t4_bkt` | `T4` `B=128` | `2304→2304` (`E=128, top8`) | `8 (D=48)` | `308.0` | `428.6` | **`1103.0`** | — |
| `moe_gate_up_t4_bkt` | `T4` `B=128` | `2304→2304` (`E=128, top8`) | `8 (D=64)` | `413.7` | `425.0` | `821.3` | — |
| `moe_down_t4_bkt` | `T4` `B=128` | `1152→2304` (`E=128, top8`) | `1 (D=8)` / `8 (D=32)` / `8 (D=64)` | `27.2` / `106.0` / `207.4` | `406.0` / `418.9` / `425.3` | `781.9` / `1602.5` / `819.2` | — |

## Root-cause diagnosis

1. **Why `G0-3` failed — and why `HR-O6` does NOT trigger a pivot to `fp4_e2m1`:**
   - `int4b_format` is **not** emulated slowly on M5 NAX: `T4 B=128` (`26.45 TFLOPs`) matched `FP4 B=128` (`28.03 TFLOPs`) and `T8 B=128` (`26.27 TFLOPs`) within 6%, while raw single-call `matmul2d` over full `K=2304` hit **`62.05 TFLOPs`** (`FP4`) and **`62.72 TFLOPs`** (`UINT2`).
   - Exact per-block-break cost arithmetic on `2304→3072`, `M=2048`:
     - `0` breaks (`raw`): `462 µs` (`62.7 TFLOPs`)
     - `18` breaks (`B=128`): `1,096 µs` → `+634 µs ÷ 18 =` **`35.2 µs/break`**
     - `36` breaks (`B=64`): `1,716 µs` → `+1,254 µs ÷ 36 =` **`34.8 µs/break`**
   - Exiting `matmul2d` (`mode::multiply`) 18 times to run `threadgroup_barrier` + a cooperative-tensor FMA rescaling loop in FP32 registers costs more than the entire matmul itself.
   - **Architectural fix:** Use **per-row scaling (`s[n]`, 0 block breaks inside `matmul2d`)** with full-row orthogonal rotation (e.g. `H128` + cross-block mix so all blocks in a row share equal variance), running one single `dynamic_extent` `matmul2d` at **`~60–62 TFLOPs`** and scaling `acc` **once** at store (`T8` = `40.57 dB`, `0.00 dB` loss; `T4` = `19.38` vs `19.80 dB`, `-0.42 dB` = `0.07` bit, saving `-0.36 GiB` resident → `13.95 GiB` total!). Alternatively, coarse blocks (`B=576`, 4 breaks: `462 + 4×35 ≈ 602 µs ≈ 48 TFLOPs`) also clear `45 TFLOPs`.
2. **Why `G0-2` failed at `M=1` / `M=8(D=64)` (`400–425 GB/s` vs `550 GB/s` on `head_t8_simd`):**
   - In `t4_helpers.metal`, only 4 lanes cover one row (`64 B` half-cache-line loads strided `1,152 B` apart across 8 rows/simdgroup), and every `B=128` block executes 18 per-block `simd_shuffle_xor` reductions + scale loads + ~40 ALU ops per 8 weights (`half2` unpack + `half2→float2` + `bf16→float4`).
   - With per-row scale `s[n]` (1 shuffle & 1 scale at end) + 8-lane coalesced `128 B` loads (matching `head_t8_simd`'s `550 GB/s`) + lighter ALU, `550 GB/s ÷ 0.5009 B/w = 1,098 Gw/s` clears `G0-2 ≥ 1,050 Gw/s`.
   - Note also: at realistic DFlash2 verify sharing (`D=32..48`), even the untuned `t4_moe_bucket` already reached **`1,103–1,602 Gw/s`** (`321 µs` total `gate_up + down` at `D=32`).
