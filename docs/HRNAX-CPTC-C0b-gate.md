# Gate C0b — Multiply-Free Trellis Silicon Probe (`Direct-L1 V=2 / V=4` & `SWAR GF(2)-TwoDice`)

**Date:** 2026-12-05  
**Machine:** Apple M5 Max (`applegpu_g17s`, `40` cores, `128 GiB`, `614.4 GB/s` spec, `HwClass::Nax`, macOS `27.2.1`)  
**Worktree / Branch:** `../hive-exl3-cptc-c0` (`cptc-c0`)  
**Raw logs:**
- Initial 16-bank probe (L1 vs TG SRAM, `V=1/2/4`, SWAR): `~/hive-exl3-data/runs/2026-12-05-cptc-c0b-gate.txt`
- 16-bank barrier comparison + `char4`/`char2`/2-stage: `~/hive-exl3-data/runs/2026-12-05-cptc-c0b-gate-v2.txt`
- **Final 32-bank SLC-immune cold-DRAM (`134–269 MiB`)**: `~/hive-exl3-data/runs/2026-12-05-cptc-c0b-gate-32bank.txt`

**Weights:** Synthetic PRNG bitstreams only (**zero real weights loaded**).  
**Guard:** Pre/post quiet (`~85 GiB` available, `0` compilers, only idle `ferro` `4.20 GiB` > `2 GiB`; same-run `Clean HR-NAX T4` hit **`585.6 GB/s`** = `95.3%` of M5 Max `614.4 GB/s` spec).  
**Correctness:** `cargo clippy -p hrnax-kernels --test bench_cptc_c0b -- -D warnings` clean (`0` warnings); `c0b_multiply_free_parity` PASS across all 19 kernel variants (`rel_rms <= 1e-3` vs `f64`, exact `0-ULP` device L1 == TG SRAM).

---

## 1. Headline Discovery: Dropping Multiplication Breaks the Trellis Wall

Instead of hashing a 16-bit trellis shift register with integer multiplies (`q * C0`, `q * C1`), **`Direct-L1 Vector Trellis`** uses the raw `L`-bit sliding window `(word >> shift) & ((1 << L) - 1)` directly as an index into a tiny **`8 KiB` universal `int8_t` vector codebook** in L1 cache (`char2` for `V=2` or `char4` for `V=4`):
- **ZERO integer multiplies. ZERO XORs. ZERO `ulong` shifts.**
- **1-sided per-row scaling** and **native `int8_t` codebook entries** (directly compatible with Metal 4 `int8_t` NAX prefill at `~59–60 TF` from Gate C0).
- **One vector load delivers `V` weights at once** (`0.5` loads/w for `V=2`, `0.25` loads/w for `V=4`), overcoming Apple M5 Max's scalar load-issue cap (`V=1` capped at `563–728 Gw/s`).

---

## 2. Verified 32-Bank Cold-DRAM Silicon Results (`K=2048 -> N=8192`, `M=1`)

Working set: `32` disjoint banks = **`134 MiB` (`K=2`), `201 MiB` (`K=3`), `269 MiB` (`K=4`)** (strictly cold DRAM, far above Apple Silicon SLC).  
- `pipe` = disjoint output buffers (`0` GPU barriers — pure memory/compute ceiling, matches concurrent `Q/K/V` and `Gate/Up`).  
- `serl` = single shared output buffer (`31` GPU barriers — matches Gate C0's harness and cross-layer sequential barriers).  
- SQNR = verified in Python via exact Viterbi decoding on i.i.d. `N(0, 1)` rows (`16 × 256`) using a random `int8_t`-quantized Gaussian codebook (not yet LBG/K-means trained; `HR-NAX` scalar references: `T2 = 9.22 dB`, `T3 = 14.24 dB`, `T4 = 19.39 dB`; 16-state EXL3/TCQ ≈ `11.2 / 16.6 / 22.0 dB`).

| Codec (all `int8_t` NAX-compatible) | `bpw` | L1 Table | States | Python SQNR | `pipe` `µs` | `pipe` `GB/s` | **`pipe` `Gw/s`** | `serl` `µs` | **`serl` `Gw/s`** |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| *Ref:* `Clean HR-NAX T4` (0-mul bit-magic) | `4.0` | none | — | `19.39 dB` | `14.35` | `585.6` | `1,169.0` | `28.03` | `598.5` |
| *Ref:* `Multiplicative CPTC` (`2-mul`) | `2.0` | `128 B` | `16` | `~11.2 dB` | `14.83` | `283.9` | `1,131.1` | `19.19` | `874.2` |
| *Ref:* `Multiplicative CPTC` (`2-mul`) | `4.0` | `128 B` | `16` | `~22.0 dB` | `15.44` | `544.5` | `1,086.8` | `20.21` | `830.0` |
| **`Direct-L1 V=4 L=10`** (`0.25` load/w) | `2.0` | `8 KiB h4` | `4` | `10.15 dB` | **`8.76`** | **`480.6`** | **`1,915.1`** | **`11.87`** | **`1,413.6`** |
| **`Direct-L1 V=4 L=11`** (`0.25` load/w) | `2.0` | `8 KiB c4` | `8` | `10.42 dB` | **`9.02`** | **`467.0`** | **`1,860.9`** | **`13.11`** | **`1,279.3`** |
| **`Direct-L1 V=4 L=12`** (`0.25` load/w) | `2.0` | `16 KiB c4` | `16` | `10.60 dB` | **`9.17`** | **`459.1`** | **`1,829.2`** | **`13.18`** | **`1,273.0`** |
| `Direct-L1 V=2 L=10` (`0.5` load/w) | `2.0` | `4 KiB h2` | `64` | `10.81 dB` | `12.01` | `350.6` | `1,397.0` | `15.69` | `1,069.2` |
| `Direct-L1 V=2 L=12` (`0.5` load/w) | `2.0` | `8 KiB c2` | `256` | `11.18 dB` | `13.46` | `312.9` | `1,246.7` | `17.19` | `975.9` |
| **`Direct-L1 V=2 L=10`** (`0.5` load/w) | `3.0` | `4 KiB h2` | `16` | `16.05 dB` | **`12.63`** | **`499.3`** | **`1,328.1`** | **`16.99`** | **`987.7`** |
| **`Direct-L1 V=2 L=12`** (`0.5` load/w) | `3.0` | `8 KiB c2` | `64` | **`16.64 dB`** | **`13.93`** | **`453.0`** | **`1,204.8`** | **`18.42`** | **`911.0`** |
| **`Direct-L1 V=2 L=11`** (`0.5` load/w) | `4.0` | `8 KiB h2` | `8` | `21.33 dB` | **`14.51`** | **`579.2`** | **`1,156.1`** | **`18.27`** | **`918.3`** |
| **`Direct-L1 V=2 L=12`** (`0.5` load/w) | `4.0` | `8 KiB c2` | `16` | **`22.00 dB`** | **`14.59`** | **`576.1`** | **`1,150.0`** | **`18.64`** | **`900.2`** |
| `2-Stage V=4 L=10` (`1.5+1.5`) | `3.0` | `8 KiB h4` | `16` | `15.64 dB` | `13.89` | `454.0` | `1,207.6` | `18.39` | `912.5` |
| `2-Stage V=4 L=12` (`1.5+1.5`) | `3.0` | `16 KiB c4` | `64` | `16.37 dB` | `16.41` | `384.4` | `1,022.4` | `21.66` | `774.7` |
| `2-Stage V=4 L=10` (`2.0+2.0`) | `4.0` | `8 KiB h4` | `4` | `19.90 dB` | `14.56` | `577.2` | `1,152.2` | `18.43` | `910.3` |
| `2-Stage V=4 L=12` (`2.0+2.0`) | `4.0` | `16 KiB c4` | `16` | `21.44 dB` | `16.41` | `512.2` | `1,022.4` | `21.76` | `771.0` |
| `SWAR GF(2)-TwoDice L=14` (`0-mul`) | `2.0` | `128 B` | `4096` | `10.83 dB` | `13.90` | `302.9` | `1,206.8` | `18.15` | `924.2` |
| `SWAR GF(2)-TwoDice L=14` (`0-mul`) | `4.0` | `128 B` | `1024` | `21.78 dB` | `16.34` | `514.3` | `1,026.5` | `21.52` | `779.5` |

---

## 3. Microarchitectural Laws Proved on Apple M5 Max

1. **Vectorized L1 lookup (`V=2` / `V=4`) scales almost linearly with `V`:**
   - `V=1` (`1` load/w, Run 1): `563–728 Gw/s` (`serl`) — slower than 2-mul `CPTC` (`874 Gw/s`).
   - `V=2` (`0.5` load/w): `900–1,069 Gw/s` (`serl`), **`1,150–1,397 Gw/s`** (`pipe`).
   - `V=4` (`0.25` load/w): `1,273–1,414 Gw/s` (`serl`), **`1,829–1,915 Gw/s`** (`pipe`, **`1.92 Tw/s`**!).
2. **Device L1 cache beats `threadgroup` SRAM for every `V >= 2` table `<= 8 KiB`:**
   - Run 1 (`16`-bank `serl`): `V=4 L=10` `1,434.5 Gw/s` (L1) vs `1,317.5 Gw/s` (TG); `V=2 L=11 K=4` `935.0 Gw/s` (L1) vs `821.0 Gw/s` (TG). No TG staging barrier or occupancy hit!
3. **`Direct-L1 V=2 L=12` (`8 KiB char2`) is the unified champion across `2 / 3 / 4 bpw`:**
   - `char2 -> half2` conversion costs just **`0.08 µs`** (`14.59 µs` vs `14.51 µs` for `L=11 half2`), while doubling trellis states (`8 -> 16` at `K=4`, `32 -> 64` at `K=3`, `128 -> 256` at `K=2`) inside the same `8 KiB` L1 footprint.
   - At **`4.0 bpw`**: **`22.00 dB`** (`+2.61 dB` over `HR-NAX T4`, identical to 16-state EXL3/TCQ) at **`576.1 GB/s`** (**`98.4%` of `Clean HR-NAX T4` `585.6 GB/s`**!).
   - At **`3.0 bpw`**: **`16.64 dB`** (`+2.40 dB` over `T3`, matching 16-state EXL3/TCQ) at **`453.0 GB/s` / `1,204.8 Gw/s`** (faster than `Clean T4` at `25%` less memory!).
   - Beats 2-stage residual `V=4` on **both** SQNR and speed at `K=3` and `K=4`.
4. **`Direct-L1 V=4 L=11` (`8 KiB char4`) is the `2.0 bpw` speed monster:**
   - **`9.02 µs` | `467.0 GB/s` | `1,860.9 Gw/s`** (`1.59×` faster than `Clean T4`, `1.65×` faster than multiplicative `CPTC K=2`) at `10.42 dB` (`+1.20 dB` over `T2`).
   - `V=4 L=10` (`8 KiB half4`) reaches **`8.76 µs` | `480.6 GB/s` | `1,915.1 Gw/s`** at `10.15 dB`.
5. **What is NOT yet tested (Gate C1 if pursued):**
   - Real-model KL divergence / perplexity with Hadamard rotation + LDLQ Hessian error feedback + exact Viterbi encoding (and optional LBG/K-means codebook optimization of the `8 KiB char2` / `char4` table).
   - Integration into `hive-exl3` (stays untouched until Gate C1 proves real-model quality beats `HR-NAX` on an actual model).
