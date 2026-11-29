# HR-NAX Speed Audit (`S0`) — Real-Width 48-Visit Decode & Dispatch Breakdown

2026-11-28, Task `S0` (`t-6b5fe6c43a`), base `main @ f5996df`.
Test harness: `crates/model-inkling2/tests/decode_audit.rs` (`cargo test -p model-inkling2 --release --test decode_audit -- --ignored --nocapture`).

## Method & Quiet Conditions

- **Machine:** Apple M5 Max (`128 GiB`, `614 GB/s` stated), quiet window (`0` compilers, `0` model processes `> 2 GiB`).
- **Model geometry:** Exact Inkling 2 Mini widths (`D=2304, I=1152, E=128, topk=8, hq=24, hkv=8, hd=128, dr=16, rel_len=1024, gate_rank=64, V=201024`, 24 layers, 48 visits = 40 sliding + 8 full; 24 un-gated + 24 message-gated).
- **Synthetic buffer sharing:** Weight `View`s are shared across layers (`1.80 GiB` total weight allocation, zero real model weights). Because weights stay hot in L2/SLC rather than streaming from DRAM, `gpu_ms` isolates the **non-DRAM floor + real KV-cache DRAM traffic** cleanly.

---

## 1. Full 48-Visit `Model::decode_with_topk` Measurements (`f5996df` Baseline)

| Config | `ctx` | `M` | Dispatches (HR-NAX / Other) | Barriers | `wall` (ms) | `gpu` (ms) | `gap` (`enc` / `sub+wake` / `io`, ms) |
|---|---:|---:|---|---:|---:|---:|---|
| `SpeedV1` (`T8/T4, f16/f16`) | `128` | `1` | `841` (`249 / 592`) | `724` | `12.818` | `11.515` | `1.285` (`0.871` / `0.357` / `0.064`) |
| `SpeedV1` (`T8/T4, f16/f16`) | `128` | `8` | `889` (`293 / 596`) | `772` | `19.541` | `18.019` | `1.531` (`0.940` / `0.495` / `0.094`) |
| `SpeedV1` (`T8/T4, f16/f16`) | `4096` | `1` | `849` (`249 / 600`) | `732` | `13.477` | `12.081` | `1.399` (`0.911` / `0.401` / `0.080`) |
| `SpeedV1` (`T8/T4, f16/f16`) | `4096` | `8` | `897` (`297 / 600`) | `780` | `20.107` | `18.553` | `1.573` (`0.995` / `0.490` / `0.075`) |
| `SpeedV1` (`T8/T4, f16/f16`) | `196608` | `1` | `849` (`249 / 600`) | `732` | `26.509` | `25.073` | `1.442` (`0.937` / `0.385` / `0.060`) |
| `SpeedV1` (`T8/T4, f16/f16`) | `196608` | `8` | `897` (`297 / 600`) | `780` | `41.549` | `40.053` | `1.533` (`0.974` / `0.485` / `0.057`) |
| `N1` (`BF16/NVFP4, kv=f16, act=f32`) | `128` | `1` | `882` (`289 / 593`) | `764` | `15.558` | `14.231` | `1.330` (`0.861` / `0.386` / `0.081`) |
| `N1` (`BF16/NVFP4, kv=f16, act=f32`) | `128` | `8` | `890` (`289 / 601`) | `772` | `24.536` | `23.086` | `1.460` (`0.923` / `0.464` / `0.085`) |
| `N1` (`BF16/NVFP4, kv=f16, act=f32`) | `196608` | `1` | `890` (`289 / 601`) | `772` | `29.252` | `27.822` | `1.474` (`1.021` / `0.408` / `0.053`) |
| `N1` (`BF16/NVFP4, kv=f16, act=f32`) | `196608` | `8` | `890` (`289 / 601`) | `772` | `46.634` | `45.133` | `1.512` (`0.997` / `0.475` / `0.061`) |
| `N1` (`BF16/NVFP4, kv=f32, act=f32`) | `196608` | `1` | `890` (`289 / 601`) | `772` | `40.319` | `38.901` | `1.425` (`0.931` / `0.423` / `0.068`) |
| `N1` (`BF16/NVFP4, kv=f32, act=f32`) | `196608` | `8` | `890` (`289 / 601`) | `772` | `53.813` | `52.325` | `1.516` (`0.956` / `0.491` / `0.076`) |

*CPU encode rate:* `0.98 – 1.15 µs/dispatch` (`0.86 – 1.02 ms` per 48-visit step).

---

## 2. Isolated Stage-by-Stage GPU Breakdown (`ctx=128` vs `196608`, SLC-warm weights)

| Stage (48-visit total, ms) | `SpeedV1` `M=1` (`128` / `196K`) | `SpeedV1` `M=8` (`128` / `196K`) | `N1(kv=f16)` `M=1` (`128` / `196K`) | `N1(kv=f16)` `M=8` (`128` / `196K`) |
|---|---:|---:|---:|---:|
| `embed_rms_norm` (`×1`) + `pass_messages` (`×2`) | `0.02` | `0.04` | `0.02` | `0.04` |
| `Stage 1` no-msg (`15S + 4F`) | `0.14` | `0.14` | `0.14` | `0.14` |
| `Stage 1` msg (`20S + 4F`: depth + gate + norm) | `0.46` | `0.71` | `0.51` | `0.75` |
| `Stage 2` attn projs (`40S + 8F` incl. `sink`, `dyn`) | `1.12` | `2.71` | `2.18` | `3.93` |
| `Stage 3a` `qr_clip + kv_conv_put` (`40S + 8F`) | `0.20` | `0.24` | `0.21` | `0.24` |
| `Stage 3b` `attend` (`40S + 8F`, real KV DRAM at `196K`) | `1.80` / `15.07` | `2.01` / `24.06` | `1.71` / `14.92` | `1.94` / `23.91` |
| `Stage 3c` `o_proj` (`×48`) | `0.49` | `0.90` | `0.81` | `1.52` |
| `Stage 4` no-msg (`×24` `attn_sconv_depth_rms`) | `0.23` | `0.23` | `0.21` | `0.20` |
| `Stage 4` msg (`×24` `sconv_depth + gate + norm`) | `0.52` | `0.75` | `0.55` | `0.79` |
| `Stage 5` `router + MoE + conv_resid` (`×48`) | `2.92` / `2.94` | `6.87` / `6.98` | `3.24` / `3.25` | `9.88` / `9.79` |
| `Final` `depth_norm + head + topk` (`×1`) | `1.01` | `1.24` | `1.04` | `1.27` |
| **Isolated sum** | `8.91` / `22.21` | `15.84` / `37.95` | `10.61` / `23.84` | `20.67` / `42.58` |

---

## 3. Ranked Top-5 Fusion & Bandwidth Targets (Guiding `S2` & `S3`)

1. **Zipf `16K T8 / 185K T4` Head (`SpeedV1` & optional `N1-Zipf`, Tasks `S1/S2/S3`):**
   - `T8` head + `topk` alone is `1.01–1.27 ms` (`~0.80 ms` DRAM weight read at `M=1`). Zipf head cuts head bytes by **`-45.7%`** (`-0.38 ms/tok` DRAM on every `M=1` and `M=8` step).
2. **`N1-C` Looped `msg_gate_apply` + Post-Gate Norm Fusion (`N1` & `SpeedV1`, Task `S3`):**
   - `Stage 1 msg` (`24×`) + `Stage 4 msg` (`24×`) currently execute `msg_gate_apply` → barrier → `norm_hfull` / `norm_split`, costing `0.98–1.06 ms` (`M=1`) and `1.46–1.54 ms` (`M=8`) across `48` extra dispatches and `48` barriers per token.
   - Fusing `msg_gate_apply_norm` (`DO_HFULL = false | true`) removes **48 dispatches + 48 barriers** on BOTH `SpeedV1` and `N1`.
3. **`N1-D` CPU Encode Fast Path (`gpu-rt/src/metal/batch.rs`, `N1` & `SpeedV1`, Task `S3`):**
   - `encode_seconds` is **`0.86–1.02 ms`** (`~1.05 µs/dispatch` across `841–897` dispatches), well above the `0.6 ms` plan threshold! Eliminating per-dispatch `Vec` allocations/clones and reducing range-scan overhead targets `-0.4 to -0.6 ms/step` on BOTH `SpeedV1` and `N1`.
4. **`N1-B` 6–8 Way `n0_bf16_multi` + BF16 Decode Bandwidth (`N1`, Tasks `S2/S3`):**
   - `N1` `Stage 2` is `2.18 ms` (`M=1`) / `3.93 ms` (`M=8`) — nearly **2×** `SpeedV1` (`1.12 / 2.71 ms`) — and leaves `sink` + dynamic `k_proj`/`v_proj` outside `n0_bf16_multi`. Expanding `n0_bf16_multi` to 8 projections + tuning BF16 decode cuts dispatches and recovers bandwidth toward `>= 500 GB/s`.
5. **Eliminate Remaining `hrnax_hfull_only` (`nch == 1` & `nch > 16`) + `T4` Attn Wave (`SpeedV1`, Tasks `S2/S3`):**
   - `decode_audit` confirmed `hrnax_hfull_only` still fires **8×/step** at `ctx=128` (`nch=1`) and `ctx=4096..196608` (`M=8` / `nch > 16`). Extending `decode_with_hfull` removes all `8` extra launches + barriers, and `AttnTier::T4` cuts tail-layer (`L18–23`) attention bytes by 2×.

---

## 4. `S3` Before-vs-After Results (`hrnax-speed-fuse`)

Same M5 Max machine, quiet window (`0` compilers, `0` model processes `> 2 GiB`).

### Full 48-Visit `Model::decode_with_topk` Comparison

| Config | `ctx` | `M` | `S0` Dispatches / Barriers | `S3` Dispatches / Barriers | `S0` `wall` (ms) | `S3` `wall` (ms) | `S0` -> `S3` `gpu` (ms) |
|---|---:|---:|---|---|---:|---:|---|
| `SpeedV1` (`T8/T4`) | `128` | `1` | `841 / 724` | `793 / 676` (`-48/-48`) | `12.818` | `13.106` | `11.515 -> 11.742` |
| `SpeedV1-v4` (`T8+L18-23 T4, Zipf`) | `128` | `1` | `841 / 724` *(vs v1)* | `793 / 676` (`-48/-48`) | `12.818` | `12.763` | `11.515 -> 11.316` |
| `SpeedV1-v4` (`T8+L18-23 T4, Zipf`) | `128` | `8` | `889 / 772` *(vs v1)* | `841 / 724` (`-48/-48`) | `19.541` | `19.652` | `18.019 -> 18.071` |
| `SpeedV1-v4` (`T8+L18-23 T4, Zipf`) | `4096` | `1` | `849 / 732` *(vs v1)* | `793 / 676` (`-56/-56`) | `13.477` | `12.849` | `12.081 -> 11.721` |
| `SpeedV1-v4` (`T8+L18-23 T4, Zipf`) | `4096` | `8` | `897 / 780` *(vs v1)* | `841 / 724` (`-56/-56`) | `20.107` | `19.850` | `18.553 -> 18.525` |
| `SpeedV1-v4` (`T8+L18-23 T4, Zipf`) | `196608` | `1` | `849 / 732` *(vs v1)* | `793 / 676` (`-56/-56`) | `26.509` | `26.210` | `25.073 -> 24.879` |
| `SpeedV1-v4` (`T8+L18-23 T4, Zipf`) | `196608` | `8` | `897 / 780` *(vs v1)* | `841 / 724` (`-56/-56`) | `41.549` | `41.902` | `40.053 -> 40.497` |
| `N1` (`kv=f16, act=f32`) | `128` | `1` | `882 / 764` | `770 / 716` (`-112/-48`) | `15.558` | `15.936` | `14.231 -> 14.632` |
| `N1` (`kv=f16, act=f32`) | `128` | `8` | `890 / 772` | `778 / 724` (`-112/-48`) | `24.536` | `24.017` | `23.086 -> 22.598` |
| `N1` (`kv=f16, act=f32`) | `196608` | `1` | `890 / 772` | `778 / 724` (`-112/-48`) | `29.252` | `29.264` | `27.822 -> 28.120` |
| `N1` (`kv=f16, act=f32`) | `196608` | `8` | `890 / 772` | `778 / 724` (`-112/-48`) | `46.634` | `46.027` | `45.133 -> 44.689` |
| `N1` (`kv=f32, act=f32`) | `196608` | `8` | `890 / 772` | `778 / 724` (`-112/-48`) | `53.813` | `53.586` | `52.325 -> 52.106` |

### Key Verified Improvements (`S0` -> `S3`)

- **Zipf `16,384 T8 / 184,640 T4` Head + `depth_rms_hfull` + `topk` (`M=1`):** `1.01 -> 0.605 ms` (`-40.1%`, **`1.67×`** on SLC-warm synthetic weights; additionally removes `211.9 MB` / `-45.7%` head weight streaming from DRAM on full real models). `M=8`: `1.24 -> 1.106 ms`.
- **Zero standalone `hrnax_hfull_only` launches:** `8×/step -> 0×/step` across all `ctx` (`128..196608`) and batch sizes (`M=1, 8`).
- **`N1-C` (`msg_gate_apply_norm` decode-only) + `N1-B` (8-way `n0d_bf16_multi`):** `-48` barriers across both `SpeedV1` (`724 -> 676`) and `N1` (`772 -> 724`), and `-112` dispatches on `N1` (`890 -> 778`). CPU encode dropped to `0.785 – 0.975 ms` (`~1.00 – 1.23 µs/dispatch`) with deduplicated `held` buffer tracking and cached pipeline state.

---

## 5. `S3+tune` Follow-Up (`hrnax-speed-tune`)

Same M5 Max machine, quiet window (`0` compilers, `0` model processes `> 2 GiB`).

### What Changed (Kept vs Rejected)

- **Kept — `ScratchPool::fine` bounded reuse & LRU cap (`crates/gpu-rt/src/scratch.rs`, `crates/serve/src/inkling.rs`):** Bounded smallest-fit lookup (`<= 2×`), optional live-byte cap (`SCRATCH_TEXT = 2.5 GiB` for `act=f16`, `SCRATCH_TEXT_F32 = 3.5 GiB` for `act=f32`), LRU stale-class eviction on alloc/drop, and `OverBudget` free-list drain+retry (prevents the `+13–15.7 GiB` 196K scratch retention seen in `W-Speed-1`).
- **Kept — Zero-alloc CPU encode (`crates/gpu-rt/src/pipes.rs`, `crates/model-inkling2/src/gpu.rs`, `crates/gpu-rt/src/metal/batch.rs`):** Pre-hashed `PipeCache::pipe` avoiding `Vec` copies on cache hits, stack input/output slice arrays in `K::run`, cached `Kit::has_nax`, pre-allocated `leases`, and batched `setBuffers_offsets_withRange` encoding (`enc = 0.754–0.872 ms`, `0.90–1.06 µs/dispatch`).
- **Kept — Removed 1-TG `msg_gate_apply_norm` decode bottleneck (`crates/model-inkling2/src/layer.rs`):** Returning decode Stage 1 / Stage 4 to parallel `msg_gate_down` (`sgs=1` for `slots=1, rows<=4`) + `msg_gate_apply` + `norm_hfull`/`norm_split`/`rms_norm` recovered `-0.4 to -0.7 ms/step` across both `SpeedV1-v4` and `N1` despite `+48` barriers.
- **Kept — `MAX_COMBINE_HFULL_NCH = 32` (`crates/model-inkling2/src/attend.rs`) & `sgs=4` `moe_m1_down_reduce_conv` (`crates/hrnax-kernels/src/routed.rs`):** Keeps 100% of sliding visits (`nch <= 9`) and `ctx <= 8K` full visits fused while routing `196K` full visits (`nch = 768`) to parallel `24×rows`-TG `COMBINE` (`-0.42 ms` GPU on `SpeedV1-v4 M=1 ctx=196608`).
- **Measured & Rejected (reverted cleanly):**
  - Coalesced 16-lane `msg_gate_apply.metal`: helped `M=1 Stage 4` by `~1 µs`, regressed `M=8 Stage 1` (`29.2 -> 35.1 µs`).
  - `NAX2_PART` on full-visit decode (`g.window == 0`): passed all `0-ULP` tests (`10/10`) but ran `1.6–2.4×` slower than register-tiled `DSIMD_PART` (`ctx=196608 M=1` `1,667 -> 3,899 µs`, `M=8` `2,770 -> 4,418 µs`).
  - Branching `if (t < cnt)` inside `R_CAP <= 8` unrolled `hrnax_t4_moe_bucket_run` loop (`t4_row_helpers.metal`): broke Metal compiler straight-line vector scheduling and regressed `M=8 Stage 5` (`141.9 -> 268.0 µs`).

### `S3` vs `S3+tune` 48-Visit `Model::decode_with_topk` Comparison

| Config | `ctx` | `M` | `S3` Dispatches / Barriers | `S3+tune` Dispatches / Barriers | `S3` `wall` (ms) | `S3+tune` `wall` (ms) | `S3` -> `S3+tune` `gpu` (ms) |
|---|---:|---:|---|---|---:|---:|---|
| `SpeedV1` (`T8/T4`) | `128` | `1` | `793 / 676` | `841 / 724` | `13.106` | **`12.074`** (`-1.032`) | `11.742 -> 10.847` |
| `SpeedV1-v4` (`T8+L18-23 T4, Zipf`) | `128` | `1` | `793 / 676` | `841 / 724` | `12.763` | **`11.825`** (`-0.938`) | `11.316 -> 10.591` |
| `SpeedV1-v4` (`T8+L18-23 T4, Zipf`) | `128` | `8` | `841 / 724` | `889 / 772` | `19.652` | **`19.113`** (`-0.539`) | `18.071 -> 17.662` |
| `SpeedV1-v4` (`T8+L18-23 T4, Zipf`) | `4096` | `1` | `793 / 676` | `841 / 724` | `12.849` | **`12.298`** (`-0.551`) | `11.721 -> 11.060` |
| `SpeedV1-v4` (`T8+L18-23 T4, Zipf`) | `4096` | `8` | `841 / 724` | `889 / 772` | `19.850` | **`19.418`** (`-0.432`) | `18.525 -> 18.024` |
| `SpeedV1-v4` (`T8+L18-23 T4, Zipf`) | `196608` | `1` | `793 / 676` | `849 / 732` | `26.210` | **`25.169`** (`-1.041`) | `24.879 -> 23.902` |
| `SpeedV1-v4` (`T8+L18-23 T4, Zipf`) | `196608` | `8` | `841 / 724` | `897 / 780` | `41.902` | **`40.950`** (`-0.952`) | `40.497 -> 39.485` |
| `N1` (`kv=f16, act=f32`) | `128` | `1` | `770 / 716` | `818 / 764` | `15.936` | **`15.276`** (`-0.660`) | `14.632 -> 14.081` |
| `N1` (`kv=f16, act=f32`) | `128` | `8` | `778 / 724` | `826 / 772` | `24.017` | **`23.467`** (`-0.550`) | `22.598 -> 22.086` |
| `N1` (`kv=f16, act=f32`) | `196608` | `1` | `778 / 724` | `826 / 772` | `29.264` | **`28.871`** (`-0.393`) | `28.120 -> 27.502` |
| `N1` (`kv=f16, act=f32`) | `196608` | `8` | `778 / 724` | `826 / 772` | `46.027` | **`45.231`** (`-0.796`) | `44.689 -> 43.832` |
| `N1` (`kv=f32, act=f32`) | `196608` | `1` | — | `826 / 772` | — | **`39.660`** | `-> 38.438` |
| `N1` (`kv=f32, act=f32`) | `196608` | `8` | `778 / 724` | `826 / 772` | `53.586` | **`52.536`** (`-1.050`) | `52.106 -> 51.106` |
