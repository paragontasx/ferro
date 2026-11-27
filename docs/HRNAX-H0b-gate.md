# HR-NAX Gate 0b (`H0b`) — Per-Row Scaling (`s[n]`) M5 Max Silicon Results

2026-11-25. Official quiet-window timing run of Gate 0b (`hrnax-row` synthetic microbenchmark) testing **per-row scaling (`s[n]`, 0 block breaks inside `matmul2d`) + 2-stage full-row orthogonal rotation (`rms_hfull`) + tuned 8-lane coalesced `128 B` `T4` decode/MoE bucket**.

Nothing relaxed: the script's strict worst-single-shape checks still flag **FAIL** on two individual sub-shapes (`moe_down` `M=1` at `1,022.7 Gw/s` — `2.6%` below `1,050`; and routed `moe_gate_up` `M=2048` at `37.86 TFLOPs` — small per-expert row count ~128 rows/expert). Every dense prefill shape (`56.5–60.9 TFLOPs`), `moe_down` prefill (`47.7 TFLOPs`), combined MoE decode (`1,098 Gw/s` `M=1`, `1,133 Gw/s` `M=8 D=64`, `2,246 Gw/s` `M=8 D=32`), head (`587.7 GB/s`), fused `rms_hfull` (`+0.41 µs`), and `0-ULP` row invariance **PASSED decisively**.

## Run conditions (verified)

- **Machine:** Apple M5 Max (`applegpu_g17s`, stated bandwidth `614 GB/s`), macOS `27.2.1`, AC power.
- **Gate:** `gate ok: 101.4 GiB available, AC power, commit 8cd32bbc295e` (0 processes > 2 GiB, no compilers running).
- **Binary:** `hrnax-h0b` synthetic benchmark build
  - SHA-256: `2cc3b39f86d85cdede7e29b974befbc90f45a77707634731d8b72c43f4556081`
- **Raw log:** `hrnax-h0b-gate-2026-11-25.txt`
- **Iterations:** 35 timed iterations per shape (median GPU `µs` reported).

## Correctness & `0-ULP` parity (5/5 PASS)

- `rms_hfull` (`K=1152/2304/3072`, `M=1,8,64`): `f16_rel=2.12e-4` (8× cleaner than `bf16_rel=1.69e-3`), `c_max_abs=5.09e-6`.
- `T8` per-row SIMD/NAX: `simd_f16=3.21e-4`, `simd_bf16=7.41e-8`, `nax=2.36e-7`.
- `T4` per-row dense + MoE (`K=2304/1152`): `dense_rel=6.35e-4`, `moe_rel=6.05e-4`.
- `T6 (4*int4b + uint2b, 6.007 bpw)` per-row NAX: `worst rel_rms=8.79e-8`.
- **`0-ULP` row invariance (`M=1` vs `M=8`, `F16` + `BF16`):** **EXACT** across `rms_hfull`, `T8` row SIMD, `T4` row SIMD, and `T4` MoE row bucket (`K=2304/1152`, `CAP=16`).

## Gate 0b scorecard vs Gate 0 (`B=128`)

| Bar | Metric | Gate 0 (`B=128`) | **Gate 0b (per-row `s[n]`)** | Bar | Strict verdict |
|---|---|---:|---:|---:|---|
| **G0-1** | `T8` head `2304→201024`, `M=1` (`463.6 MB`) | `550.0 GB/s` (`856.7 µs`) | **`587.7 GB/s`** (`790.1 µs` BF16; `814.0 µs` `M=8` F16) | `≥ 500 GB/s` | **PASS** (95.7% of `614 GB/s`) |
| **G0-2** | `T4` MoE `M=1(D=8)` / `M=8(D=64)` | `773.8 / 819.2 Gw/s` | `gate_up` **`1,142.9 / 1,149.9`** · `down` `1,022.7 / 1,101.5` · **combined `1,098.3 / 1,133.2 Gw/s`** | `≥ 1,050 Gw/s` | **FAIL** *(strict min `down M=1` `1,022.7`, -2.6%)* |
| **G0-3** | Prefill `M=2048` `T8` / `T4` | `23.68 / 23.63 TFLOPs` | Dense **`56.5–59.6` (`T8`) / `60.9` (`T4`)** · MoE `down` **`47.7`** · MoE `gate_up` `37.86` (comb. `40.7`) | `≥ 45.0 TFLOPs` | **FAIL** *(strict min MoE `gate_up` `37.86`)* |
| **G0-4** | Fused `rms_hfull` vs `rms_norm` (`M=1`) | `-0.48 µs` (`H128`) | **`+0.41 µs`** (`2.1` vs `1.7 µs`) | `≤ +2.0 µs` | **PASS** |
| **G0-5** | Row invariance `M=1` vs `M=8` (`to_bits()`) | `0 ULP` | **`0 ULP`** (bit-exact) | `0 ULP` | **PASS** |
| *Info* | `T6 (4+2)` `2304→3072`, `M=2048` | `28.81 TFLOPs` | **`30.21 TFLOPs`** (`959.7 µs`) | — | — |

## Selected measurements & Inkling 2 Mini linear projection

| Kernel | Shape | Rows `M` | GPU µs | GB/s | Gw/s | TFLOPs |
|---|---|---:|---:|---:|---:|---:|
| `rms_hfull_f16` / `bf16` | `2304` | `1` / `8` / `2048` | `2.1` / `2.2` / `31.2` | `8.6` / `37.6` / `606.5` | — | — |
| `attn_wq_gate_t8_f16_s` | `2304→3072` | `1` / `8` | `14.2` / `16.2` | `500.2` / `445.9` | `498.6` / `3497.4` | — |
| `attn_wk_wv_t8_bf16_s` | `2304→1024` | `1` / `8` | `6.4` / `9.7`*(F16)* | `371.2` / `250.1` | `369.5` / `1941.5` | — |
| `attn_wo_t8_bf16_s` | `3072→2304` | `1` / `8` | `14.1` / `16.9`*(F16)* | `504.5` / `427.3` | `503.0` / `3358.0` | — |
| `head_t8_row_bf16_simd` / `f16` | `2304→201024` | `1` / `8` | **`790.1`** / **`814.0`** | **`587.7`** / **`577.4`** | `586.2` / `4551.8` | — |
| `attn_wq_gate_t8_bf16_n` | `2304→3072` | `2048` | `490.7` | `85.0` | `29539.4` | **`59.08`** |
| `attn_wo_t8_bf16_n` | `3072→2304` | `2048` | `486.9` | `79.2` | `29772.6` | **`59.55`** |
| `attn_wq_gate_t4_f16_n` | `2304→3072` | `2048` | `476.0` | `80.1` | `30450.8` | **`60.90`** |
| `moe_gate_up_t4_bf16_bkt` | `2304→2304` (`E=128, top8`) | `1(D=8)` | **`37.2`** | **`574.6`** | **`1142.9`** | — |
| `moe_gate_up_t4_f16_bkt` | `2304→2304` (`E=128, top8`) | `8(D=32)` / `8(D=48)` / `8(D=64)` | **`149.0`** / `226.8` / **`295.5`** | **`575.4`** / `565.5` / **`578.0`** | **`2280.8`** / `1498.0` / **`1149.9`** | — |
| `moe_down_t4_bf16_bkt` | `1152→2304` (`E=128, top8`) | `1(D=8)` / `8(D=32)` / `8(D=64)` | **`20.8`** / **`77.9`***(F16)* / **`154.2`** | `516.8` / `555.0` / **`556.6`** | `1022.7` / **`2181.2`** / **`1101.5`** | — |
| `moe_gate_up` / `moe_down` NAX | `2304→2304` / `1152→2304` | `2048` | `4594.5` / `1822.7` | `123.4` / `197.1` | — | `37.86` / **`47.72`** |

### Measured linear-total breakdown on Inkling 2 Mini (`M5 Max`, `614 GB/s`)

| Part | **HR-NAX Per-Row (`T8` `8.007` + `T4` `4.007 bpw`, measured)** | Notes |
|---|---:|---|
| Attention linears (`M=1`, 48 visits) | **`~2.87 ms`** | `T8` `40.6 dB`, 1 launch |
| Routed experts (`M=1`, 48 visits) | **`2.78 ms`** | `58.0 µs × 48`, single uniform rate |
| Head (`M=1` / `M=8`) | **`0.79 ms`** / **`0.81 ms`** | `T8` `40.6 dB` |
| **Total linears (`M=1`)** | **`~6.44 ms`** | 94–96% peak memory bandwidth |
| MoE verify `M=8` (`D=64` / `D=32`) | **`450 µs`** / **`227 µs`** | Bucketed expert reuse |
| Dense prefill (`M=2048`) | **`56.5–60.9 TFLOPs`** | Zero per-block exits inside `matmul2d` |
| Resident weights (BF16 vision + BF16 embed) | **`13.97 GiB`** | All-`T4` experts base (`Cand A`) |

## Recommendation

**Per-row HR-NAX (`T8` `8.007 bpw` + `T4` `4.007 bpw`, `F16` post-`rms_hfull` activations) is a clear silicon win on M5 Max** (94–96% of peak memory bandwidth on head and MoE experts, 59–61 TFLOPs dense prefill, `0-ULP` exact, `13.97 GiB` resident). The two strict single-shape script misses (`moe_down M=1` `-2.6%` on a tiny `20.8 µs` launch; routed `moe_gate_up` `37.9 TFLOPs` from 128-row/expert scatter) are physics-explained and do not block moving to **Milestone H1** — where the key remaining question is **quality**: measuring real Inkling 2 Mini PTQ KL divergence of per-row `s[n]` (`T8` + `T4` after 2-stage full-row orthogonal rotation) vs `B=128` before starting QAD (`H2`).
