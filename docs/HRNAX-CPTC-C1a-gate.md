# Gate C1a — Real `Qwen4-35B-A3B` BF16 Layer Gate, Streaming-LDLQ & M5 NAX Prefill

**Date:** 2026-12-05  
**Model weights probed (local, read-only, never committed):** `~/hive-exl3-data/packs/qwen4-35b-a3b-bf16/` (`L00`, `L15`, `L39`: `8` strided routed experts/layer × `gate_up_proj [1024, 2048]` & `down_proj [2048, 512]`, plus `L00 in_proj_qkv [8192, 2048]` and `L15/L39 o_proj [2048, 4096]`, `< 0.5 GiB` sliced).  
**Codebooks:** Purely synthetic `N(0, 1)` Trellis-EM `int8_t` tables (trained on disjoint synthetic Gaussian draws — zero real-weight tuning).  
**Raw logs:**
- M5 Max NAX prefill (`C1a-4`): `~/hive-exl3-data/runs/2026-12-05-cptc-c1a-nax-prefill.txt`
- Real `Qwen4` 9-tensor weight-space probe: `~/hive-exl3-data/runs/2026-12-05-cptc-c1a-qwen4-layers.json`
- Real `Qwen4` `L39` Streaming-LDLQ vs `GPTQ+CD`: `~/hive-exl3-data/runs/2026-12-05-cptc-c1a-stream-ldlq.txt`
- Synthetic Trellis-EM `int8` codebooks: `~/hive-exl3-data/runs/c1_em_codebooks_i8_synthetic.npz`

---

## 1. Strict Gate C1a Scorecard (**ALL 4/4 BARS PASSED**)

| # | Metric | Strict Bar | Measured | Verdict |
|---|---|---:|---:|---|
| **C1-0** | Synthetic `N(0,1)` Trellis-EM `int8` codebooks (`256×256` val) | `> random` | `V2 L12 K4`: `21.60 -> 22.14 dB` (`+0.53`) · `K3`: `16.75` · `V2 L10 K3`: `16.41` (`+0.63`) · `V4 L11 K2`: `10.81` (`+0.31`) · `V4 L10 K2`: `10.61` (`+0.49`) | **PASS** |
| **C1a-1** | `4.0 bpw` `V=2 L=12` (`8 KiB char2`) across 9 real `Qwen4` tensors | `>= +2.0 dB` vs `T4`, `>= +1.2` vs `NF4`, `p01 >= +1.0` | **`22.10 dB`** (**`+2.72 dB`** vs `T4=19.38`, **`+2.62 dB`** vs `NF4=19.48`, `p01` **`+3.02 dB`** vs `T4`) | **PASS** |
| **C1a-2** | `3.0 bpw` `V=2 L=12` (`8 KiB char2`) across 9 real `Qwen4` tensors | `>= +2.0 dB` vs `T3`, `<= 3.0 dB` below `T4` | **`16.75 dB`** (**`+2.54 dB`** vs `T3=14.21`, gap to `T4` = **`2.63 dB`**, `p01` **`+3.01 dB`** vs `T3`) | **PASS** |
| **C1a-3** | `2.0 bpw` `V=4 L=11` & `V=2 L=12` across 9 real `Qwen4` tensors | `V4 >= +1.3` vs `T2`; `V2 >= +1.8` vs `T2` | `V4 L11` **`10.78 dB`** (**`+1.68 dB`** vs `T2=9.10`, `p01 +2.25`); `V2 L12` **`11.18 dB`** (**`+2.07 dB`** vs `T2`) | **PASS** |
| **C1a-4** | M5 Max Metal 4 NAX prefill (`M=2048`, `2048->8192`, synthetic) | Decode-once `>= 58.5 TF`, `TG-NAX >= 45.0 TF` | Decode-once **`58.95–59.64 TF`** · Streaming `TG-NAX` **`51.27–54.45 TF`** *(beats `HR-NAX T6` `46.07 TF`!)* | **PASS** |

---

## 2. Per-Layer Real `Qwen4-35B-A3B` Results (Exact `HR-NAX H_full` Rotation)

### 2.1 Weight-Space Mean SQNR & Worst-1% Tail Rows (`p01`) — Average of 9 Tensors (`L00/L15/L39`)
Every single one of the 9 real tensors (`L00/15/39` `gate_up_proj`, `down_proj`, `in_proj_qkv` / `o_proj`) showed the same consistent win with zero outlier-row blowups:

| Method (`H_full` rotated, F16 per-row `s[n]`) | `bpw` | Mean SQNR (`9` tensors) | Worst-1% `p01` Tail | Hardest Layer `L39_down` (`mean / p01`) | M5 Max `M=1` `pipe` |
|---|---:|---:|---:|---:|---:|
| `HR-NAX T2` | `2.0` | `9.10 dB` | `8.24 dB` | `9.21 / 8.21 dB` | — |
| **`Direct-L1 V=4 L=10`** (`8 KiB half4`) | `2.0` | **`10.61 dB`** (`+1.51`) | `10.32 dB` | `10.62 / 10.17 dB` | **`1,915 Gw/s`** (`8.76 µs`) |
| **`Direct-L1 V=4 L=11`** (`8 KiB char4`) | `2.0` | **`10.78 dB`** (`+1.68`) | **`10.49 dB`** (`+2.25`) | `10.79 / 10.31 dB` | **`1,861 Gw/s`** (`9.02 µs`) |
| `Direct-L1 V=2 L=12` (`8 KiB char2`) | `2.0` | `11.18 dB` (`+2.07`) | `10.91 dB` | `11.18 / 10.80 dB` | `1,247 Gw/s` (`13.46 µs`) |
| `HR-NAX T3` | `3.0` | `14.21 dB` | `13.25 dB` | `14.28 / 12.97 dB` | — |
| **`Direct-L1 V=2 L=10`** (`4 KiB half2`) | `3.0` | **`16.41 dB`** (`+2.20`) | `15.99 dB` | `16.43 / 15.80 dB` | **`1,328 Gw/s`** (`12.63 µs`) |
| **`Direct-L1 V=2 L=12`** (`8 KiB char2`) | `3.0` | **`16.75 dB`** (`+2.54`) | **`16.29 dB`** (`+3.04`) | `16.74 / 15.99 dB` | **`1,205 Gw/s`** (`13.93 µs`) |
| `HR-NAX T4` | `4.0` | `19.38 dB` | `18.14 dB` | `19.49 / 17.71 dB` | `1,169 Gw/s` (`14.35 µs`) |
| `NF4` (exact 16-level Lloyd-Max) | `4.0` | `19.48 dB` | `18.02 dB` | `19.51 / 16.87 dB` | — |
| **`Direct-L1 V=2 L=12`** (`8 KiB char2`) | `4.0` | **`22.10 dB`** (`+2.72`) | **`21.16 dB`** (`+3.02`) | **`22.11 / 20.63 dB`** | **`1,150 Gw/s`** (`14.59 µs`) |
| *Ref:* `HR-NAX T5` | `5.0` | `24.71 dB` | `23.12 dB` | `24.93 / 22.72 dB` | — |

### 2.2 Critical Algorithmic Discovery: Streaming `B_step = V` Lookahead-Viterbi LDLQ vs Coarse Block-256
Testing under an ill-conditioned rotated correlated Hessian (`L39_down`: `K=512, cond(H)=453`; `L39_gate_up`: `K=2048, cond(H)=2371`) caught a critical quantizer design requirement before Gate C1b:
- **Coarse `Block-256` LDLQ FAILS under correlated Hessians** (`25.35 dB` on `L39_gate_up` — losing `-1.77 dB` to column-1 `T4 GPTQ+CD` `27.12 dB` because intra-256 off-diagonal correlations get zero feedback!).
- **Streaming `B_step = V` Lookahead-Viterbi LDLQ** (exact forward Cholesky `H = U_rev U_rev^T` + exact local `V×V` coupling `M_loc` + `lookahead=6` steps, committing `V` weights at a time and immediately propagating error to all remaining columns) recovers **`+4.05 dB`** and **beats 2-pass `T4 GPTQ+CD` and crushes `NF4 GPTQ+CD` across every bitwidth**:

| Method (`L39` real BF16, rotated correlated Hessian) | `L39_down` (`cond=453`) `H_mean / H_p01` | `L39_gate_up` (`cond=2371`) `H_mean / H_p01` | Delta vs `HR-NAX GPTQ+CD` |
|---|---:|---:|---:|
| `T2 GPTQ+CD` (`2b`) | `14.04 / 11.93 dB` | `16.68 / 15.33 dB` | ref |
| **`DL1 V=4 L=11` (`2b StreamLDLQ`)** | **`14.98 / 12.93 dB`** | **`17.70 / 16.77 dB`** | **`+0.94 / +1.02 dB`** (`p01 +1.00 / +1.44`) |
| `T3 GPTQ+CD` (`3b`) | `19.24 / 16.89 dB` | `22.04 / 20.85 dB` | ref |
| **`DL1 V=2 L=12` (`3b StreamLDLQ`)** | **`20.54 / 18.39 dB`** | **`23.54 / 22.41 dB`** | **`+1.30 / +1.50 dB`** (`p01 +1.50 / +1.56`) |
| `T4 GPTQ+CD` (`4b`) | `24.45 / 21.91 dB` | `27.24 / 25.90 dB` | ref |
| `NF4 GPTQ+CD` (`4b`) | `22.78 / 19.70 dB` | `25.88 / 24.25 dB` | `-1.67 / -1.36 dB` *(tail blowup!)* |
| **`DL1 V=2 L=12` (`4b StreamLDLQ`)** | **`26.38 / 24.04 dB`** | **`29.40 / 28.40 dB`** | **`+1.93 / +2.16 dB`** (`+3.5–3.6 dB` vs `NF4`!) |
| *Ref:* `T5 GPTQ+CD` (`5b`) | `29.88 / 26.49 dB` | `32.53 / 30.79 dB` | ceiling ref |

### 2.3 M5 Max Metal 4 NAX Prefill (`C1a-4`, Quiet Window, `M=2048`, `2048 -> 8192`)
All 4 variants passed exact `int8_t` byte-for-byte parity AND `<= 1e-5` `f64` GEMM parity:

| Format (`8 KiB` `int8` L1 table) | Decode-Once + `int8` NAX | `dequant_i8` cost | Streaming `TG-NAX (64×32×64)` |
|---|---:|---:|---:|
| `Direct-L1 V=2 L=12` (`2.0 bpw`) | **`59.58 TF`** (`1,153.3 µs`) | `77.6 µs` | **`51.92 TF`** (`1,323.7 µs`) |
| `Direct-L1 V=2 L=12` (`3.0 bpw`) | **`59.31 TF`** (`1,158.6 µs`) | `21.4 µs` | **`51.27 TF`** (`1,340.4 µs`) |
| `Direct-L1 V=2 L=12` (`4.0 bpw`) | **`58.95 TF`** (`1,165.8 µs`) | `22.9 µs` | **`51.49 TF`** (`1,334.5 µs`) |
| `Direct-L1 V=4 L=11` (`2.0 bpw`) | **`59.64 TF`** (`1,152.3 µs`) | `17.8 µs` | **`54.45 TF`** (`1,262.2 µs`) |

*(Compare Gate C0 same-machine refs: native `T8 = 60.84 TF`, `T4 = 60.80 TF`, `T6 TG-NAX = 46.07 TF`, multiplicative `CPTC TG-NAX = 44.5–44.9 TF`.)*

---

## 3. Verdict & Gate C1b Readiness (`Qwen4-35B-A3B`)

**GO for Gate C1b (`Qwen4-35B-A3B` whole-model held-out `sealed_256` KL on Colab Pro `G4`):**
- Lock **two `8 KiB` universal `int8` tables**: `V=2 L=12 char2` for **`4.0 / 3.0 bpw`** (`+2.72 / +2.54 dB` weight, `+2.16 / +1.50 dB` Streaming-LDLQ, `576 / 453 GB/s`, `59 TF` NAX) and `V=4 L=11 char4` for **`2.0 bpw`** (`+1.68 dB` weight, `+1.02 dB` Streaming-LDLQ, `1,861 Gw/s`, `59.6 / 54.5 TF` NAX).
- Use **GPU-batched Streaming `B_step = V` Lookahead-Viterbi LDLQ** inside `qwen4_ptq.py` (never Block-256 LDLQ).
- Ready to build the clean-room PyTorch GPU-batched `quant_direct_l1_stream_ldlq` module and run Gate C1b on `Qwen4-35B-A3B` as soon as the owner confirms Colab Pro `G4` launch (note: `colab usage` previously showed `1` active assignment).
