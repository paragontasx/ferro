# Qwen4-35B-A3B Speed & Fusion Audit (`Wave Q7-3` — `q7-qwen4-hrnax-fuse`)

**Date:** 2026-12-04 (structural) · 2026-12-05 (quiet-window M5 Max timings & live `Q1-128G-final` silicon runs)  
**Branch:** `qwen4` (`17e6a5f`, containing `q7-qwen4-hrnax-fuse` merged from base `4093516`)  
**Hardware:** Apple M5 Max (`128 GiB` Unified Memory, `HwClass::Nax`, Metal 4 `mpp::tensor_ops::matmul2d`)  
**Test Harness:** `crates/model-qwen4/tests/decode_audit.rs`  
- Deterministic structural & `0-ULP` audit (run & verified below):  
  `cargo test --release -p model-qwen4 --test decode_audit synthetic_40l_qwen4_structural_audit -- --ignored --nocapture`
- Timed silicon latency & throughput audit (**`VERIFIED IN QUIET WINDOW`** — see §3):  
  `cargo test --release -p model-qwen4 --test decode_audit synthetic_40l_qwen4_decode_and_prefill_audit -- --ignored --nocapture`

---

## 0. Method & Quiet-Window Discipline

- **Zero real model weights:** `crates/model-qwen4/src/bench_synth.rs` builds a rotating SLC-cold synthetic weight bank (`2.36 – 3.77 GiB` Metal residency) at exact 40-layer `Qwen4-35B-A3B` geometry (`H = 2048`, `hc_count = 4`, `hc_width = 8192`, `30L` GatedDeltaNet `16K/32V × 128` + `10L` QSA `16Q/2KV × 256` with `4Q/1KV × 128` sparse indexer, `E = 256`, `top_k = 8`, `I = 512`, `I_shared = 512`, `V = 248,320`, `KvDtype::Q8`, default `Elem::BF16` activations).
- **Quiet-machine compliance (`AGENTS.md`):** During initial Q7-3 closeout (`2026-12-04`), `Lowatt.app/Contents/MacOS/ferro` (`PID 85696`) was resident at `44.20 GiB` RSS, so only deterministic structural metrics were run. On `2026-12-05`, after the owner authorized unloading the resident server (`PID 24198`, `46.50 GiB`) and verifying `0` processes `> 2 GiB` and `0` compilers active, both the full 40L synthetic timed `decode_audit` (§3) and live real-silicon `Q1-128G-final` + `ple_ngram_bf16.safetensors` runs (§3.1) were executed on the quiet M5 Max.

---

## 1. Exact `hrnax-v6` Preflight GPU Byte Bills (`bill.rs` / `hrnax_ref::resident_budget_qwen4_v6`)

Verified directly by `hrnax_v6_weight_bytes` + `compute_bill` (external Q8 PLE disk size `19.65 GiB`, optional DFlash2 drafter `0.48 GiB`, fixed recurrent state `63.11 MiB/slot`, `128K` Q8 KV + indexer `1.348 GiB/slot`, `1M` Q8 KV + indexer `10.781 GiB/slot`):

| Profile | Tensors | Attn | Experts | Head | Embed | Plain (HC/Ctrl/PLE-proj) | Vision | Core GPU | GPU Weights | PLE Wired | Rec + Snap | KV + Idx | Scratch | **Total Wired** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`S1-32G` P1 Compact** (`mmap` PLE, `1×128K` Q8, no ViT/DFlash) | `1,783` | `1.310` | `16.692` | `0.254` | `0.481` | `0.751` | `0.000` | **`19.488 GiB`** (`20,924,886,144 B`) | `19.488` | **`0.000`** | `63.11 MiB` | `1.348` | `1.20` | **`22.097 GiB`** |
| **`S1-32G` P2 Vision+DFlash2** (`mmap` PLE, `1×128K` Q8) | `2,116` | `1.310` | `16.692` | `0.254` | `0.481` | `0.751` | `0.832` | `19.488 GiB` | `20.800` | **`0.000`** | `126.23 MiB` | `1.348` | `1.30` | **`23.571 GiB`** |
| **`Q1-128G` (T8 DN + BF16 QSA) P3 Daily** (Resident Q8 PLE, `2×256K` Q8) | `1,976` | `1.564` | `23.154` | `0.474` | `0.947` | `0.751` | `0.832` | **`26.891 GiB`** (`28,873,766,016 B`) | `28.203` | `19.650` | `252.45 MiB` | `5.391` | `2.00` | **`55.490 GiB`** |
| **`Q1-128G` (T8 DN + BF16 QSA) P4 1M** (Resident Q8 PLE, `1×1M` Q8) | `1,976` | `1.564` | `23.154` | `0.474` | `0.947` | `0.751` | `0.832` | `26.891 GiB` | `28.203` | `19.650` | `126.23 MiB` | `10.781` | `2.50` | **`61.257 GiB`** |
| **`Q1-128G` (BF16 DN+QSA) P4 1M** (`mmap` PLE, `1×1M` Q8) | `1,826` | `2.500` | `23.154` | `0.474` | `0.947` | `0.751` | `0.832` | `27.827 GiB` (`29,879,170,176 B`) | `29.139` | **`0.000`** | `126.23 MiB` | `10.781` | `2.50` | **`42.543 GiB`** |

*Note:* External `--ple-mode mmap` consistently bills **`0.000 GiB`** wired GPU RAM (only a bounded `~100 MiB` CPU CLOCK cache is lazily populated on host RAM).

---

## 2. Verified 40-Layer Deterministic Structural Audit (M5 Max Metal)

### 2.1 Before vs. After Q7-3 Dispatch Reduction (40 Layers, `M=1` Decode)

| Subsystem | Q6b Baseline (`qwen4 @ 4093516`) | Q7-3 Verified (`q7-qwen4-hrnax-fuse`) | Delta | Notes |
|---|---:|---:|---:|---|
| **Hyper-Connections (`81` blocks)** | `485` dispatches/tok (`6`/block) | **`162` dispatches/tok** (`81` `hc_decode2_nd` + `81` `hc_decode2_u2`) | **`-323` (`-66.6%`)** | Ping-pong `h_bufs[2]` + deferred residual writeback; zero `[8192]` DRAM intermediates |
| **DeltaNet non-matmul (`30` layers)** | `180` dispatches/tok (`6`/layer) | **`30` dispatches/tok** (`30` `dn_decode_fused`) | **`-150` (`-83.3%`)** | 1 TG (`256` threads) per `k_head`; fuses conv1d+SiLU, L2-norm, decay/beta, coalesced `float4` `S` recurrence, gated RMSNorm, and `conv_state` update |
| **Combined Fusion Reduction** | `665` dispatches/tok | **`192` dispatches/tok** | **`-473` (`-71.1%`)** | Strict `0-ULP` preserved (`M=1 == M=8`) |

### 2.2 Full 40-Layer Metal Dispatch, Barrier, `0-ULP`, and `ScratchPool` Verification

| Profile (`act=BF16, kv=Q8`) | Synth GPU Res | `M=1` Dense (`ctx=129`) Disp / Barr | `M=1` Sparse (`ctx=4097`) Disp / Barr | `M=8` Verify Disp / Barr | **40L `M=8 == M=1` `0-ULP`** (`8 × 248,320` logits) | `M=2048` Peak `ScratchPool` (`alloc / reuse`) |
|---|---:|---:|---:|---:|---|---:|
| **`HRNAX-S1` (`32G` Profile)** | `2.36 GiB` | `926 / 745` (`363 q4 / 562 hr / 1 ops`) | `956 / 765` (`393 q4 / 562 hr / 1 ops`) | `1,047 / 785` | **PASS** (`1,986,560 / 1,986,560` bitwise identical) | `2,050.2 MiB` (`740` bufs / `5,170` reused) |
| **`HRNAX-Q1` (`128G` Profile)** | `2.86 GiB` | `906 / 725` (`362 q4 / 542 hr / 2 ops`) | `936 / 745` (`392 q4 / 542 hr / 2 ops`) | `1,027 / 765` | **PASS** (`1,986,560 / 1,986,560` bitwise identical) | `2,050.2 MiB` (`740` bufs / `5,170` reused) |
| **`BF16 + Q7 Fusions`** | `3.77 GiB` | **`725 / 584`** (`482 q4 / 241 hr / 2 ops`) | **`755 / 604`** (`512 q4 / 241 hr / 2 ops`) | **`846 / 624`** | **PASS** (`1,986,560 / 1,986,560` bitwise identical) | **`783.0 MiB`** (`172` bufs / `1,098` reused) |

*ScratchPool arithmetic note:* With bounded mid-prefill command-buffer flushing (`every 2 layers` at `rows >= 1024`, `every 4 layers` at `rows >= 512`, `every 8 layers` at `rows >= 256`), `M=2048` prefill reuses `87.5%` of scratch allocations (`5,170 / 5,910`) and peaks at `2.00 GiB` for HR-NAX (`783 MiB` for BF16) — well inside `Q1-128G`'s `2.50 GiB` scratch allowance. On `32 GiB` hosts running `S1-32G` with strict `1.20 GiB` scratch caps, `QWEN4_MODEL_CHUNK` can be overridden to `512` or `1024` (scaling peak scratch linearly with `rows`), with verified **`0.0000e0` KL / `0.0000e0` max-abs** parity (`hrnax_parity::hrnax_v6_chunk_invariance_2048_vs_512_and_bounded_prefill_flush`).

### 2.3 Exact `M=1` Dense (`ctx=129`) Per-Kernel Launch Histogram (40 Layers)

| Kernel Family / Name | `HRNAX-S1` | `HRNAX-Q1` | `BF16 + Q7` | Role |
|---|---:|---:|---:|---|
| `qwen4_hc_decode2_nd` | `81` | `81` | `81` | Fused HC Pass 1 (`prev_resid + RMSNorm + lowrank proj + alpha/beta`) |
| `qwen4_hc_decode2_u2` | `81` | `81` | `81` | Fused HC Pass 2 (`H_mix + H_pre + branch RMSNorm`, ping-pong `H`) |
| `qwen4_dn_decode_fused` | `30` | `30` | `30` | Single-dispatch DeltaNet decode (conv1d+SiLU+L2+decay+S+norm+state) |
| `qwen4_qsa_{q_split_norm_rope,kv_put_q8,idx_update_tail,fast_q8,split_combine}` | `50` (`10×5`) | `50` (`10×5`) | `50` (`10×5`) | `10L` QSA decode (`+30` sparse indexer launches at `ctx > 2048`) |
| `qwen4_moe_{route_topk,swiglu_split}` | `80` (`40×2`) | `80` (`40×2`) | `80` (`40×2`) | Router top-8 softmax + shared SwiGLU |
| `qwen4_moe_add_shared` / `qwen4_moe_combine` | `40` | `40` | `40` | Routed + gated shared expert combine |
| `qwen4_moe_bf16_vec_m1` + `qwen4_moe_swiglu_fused` | `0` | `0` | `120` (`80+40`) | BF16 routed MoE path |
| `qwen4_embed_int8_b128` / `ops_gather_rows` | `1` (`int8`) | `1` (`gather`) | `1` (`gather`) | Token embedding lookup (`INT8 block_128` vs `BF16`) |
| `hrnax_split_t8_t6_t4_moe_m1_row` | `80` (`40×2`) | `80` (`40×2`) | `0` | Contiguous `SplitT8T6T4` routed MoE (`gate_up` + `down`) |
| `hrnax_mid_softcap_hfull` + `hrnax_moe_reduce` | `80` (`40×2`) | `80` (`40×2`) | `0` | SwiGLU + `[-65504, 65504]` FP16 clamp + FWHT + weighted reduce |
| `hrnax_hfull_only` + `hrnax_hfull_only_multi` | `161` (`121+40`) | `141` (`101+40`) | `0` | Standalone input FWHT (`BF16 -> F16` rotated) for dense/MoE/head |
| `hrnax_t8_decode_{multi,row}` | `160` (`80+80`) | `141` (`70+71`) | `0` | Dense `T8` projections (`S1`: all dense; `Q1`: DN+shared+`T8` head) |
| `hrnax_n0d_bf16_{multi,row}` | `80` (`70+10`) | `100` (`80+20`) | `241` (`150+91`) | Dense `BF16` projections (router, shared gate, indexer, QSA on `Q1`) |
| `hrnax_head_zipf_softcap` | `1` | `0` | `0` | Zipf `248,320` (`16K T8 / 232K T4`, `softcap = 0`) head |
| `ops_argmax` | `1` | `1` | `1` | Greedy argmax on FP32 logits |
| **Total Dispatches (`ctx=129`)** | **`926`** | **`906`** | **`725`** | **`+30` sparse indexer dispatches at `ctx = 4097`** |

---

## 3. Timed M5 Max Silicon Measurements — Verified in Quiet Window (`2026-12-05`)

Executed on quiet M5 Max (`0` compilers, `0` processes `> 2 GiB`, `qwen4 @ 17e6a5f`, `1 passed; 0 failed` in `24.67s`):

| Profile (`act=BF16, kv=Q8`) | `M=1` Dense (`ctx~150`) wall / gpu (ms) | `M=1` Sparse (`ctx=4111`) wall / gpu (ms) | `M=8` Verify (`40L`) wall / gpu (ms/rd) | `M=512` Prefill wall (ms) / `p-tok/s` | `M=2048` Prefill wall (ms) / `p-tok/s` |
|---|---|---|---|---|---|
| **`HRNAX-S1` (`32G` Profile)** | **`14.55 / 13.47 ms`** (`68.7 / 74.2 tok/s`, enc `0.77 ms`) | **`14.91 / 13.81 ms`** (`67.1 / 72.4 tok/s`) | **`56.81 / 50.02 ms/rd`** (`88.0 tok/s` @ 5 tok/rd, **`0-ULP` PASS**) | **`152.9 ms`** / **`3,350 p-tok/s`** | **`436.1 ms`** / **`4,697 p-tok/s`** |
| **`HRNAX-Q1` (`128G` Profile)** | **`15.87 / 14.79 ms`** (`63.0 / 67.6 tok/s`, enc `0.73 ms`) | **`16.21 / 15.13 ms`** (`61.7 / 66.1 tok/s`) | **`59.20 / 52.29 ms/rd`** (`84.5 tok/s` @ 5 tok/rd, **`0-ULP` PASS**) | **`200.3 ms`** / **`2,556 p-tok/s`** | **`464.7 ms`** / **`4,407 p-tok/s`** |
| **`BF16 + Q7 Fusions`** | `20.24 / 19.25 ms` (`49.4 / 52.0 tok/s`, enc `0.74 ms`) | `20.31 / 19.45 ms` (`49.2 / 51.4 tok/s`) | `74.96 / 68.26 ms/rd` (`66.7 tok/s` @ 5 tok/rd, **`0-ULP` PASS**) | `375.4 ms` / `1,364 p-tok/s` | `738.2 ms` / `2,774 p-tok/s` |

*Relative speedups vs. `BF16 + Q7 Fusions` (quiet 40L synthetic):*
- `HRNAX-S1`: **`1.39×`** `M=1` dense decode (`68.7` vs `49.4 tok/s`), **`1.32×`** `M=8` verify, **`2.46×`** `M=512` prefill, **`1.69×`** `M=2048` prefill.
- `HRNAX-Q1`: **`1.28×`** `M=1` dense decode (`63.0` vs `49.4 tok/s`), **`1.27×`** `M=8` verify, **`1.87×`** `M=512` prefill, **`1.59×`** `M=2048` prefill.

*(Isolated `hrnax-kernels` microbenchmark reference from `docs/HRNAX-QWEN4-G0.md` on the same M5 Max in a quiet window: `SplitT8T6T4` MoE `M=1` chain `41.4 µs` `S1` / `48.8 µs` `Q1` → `1.66 / 1.95 ms` across 40 layers; Zipf `248K` head `0.482 ms` at `565.7 GB/s`; `M=2048` MoE NAX chain `34.3 TF` `S1` / `29.2 TF` `Q1`.)*

### 3.1 Live Real-Silicon `Q1-128G-final` + `ple_ngram_bf16.safetensors` (`--serve`, `mmap` PLE)

Measured in the same quiet window on M5 Max with `/Users/inference/hive-exl3-data/builds/hivengine-qwen4-17e6a5f` (`qwen4 @ 17e6a5f`), real Stage 4 pack `qwen4-35b-a3b-hrnax-q1-final` (`27.841 GiB`, `6.160 bpw`, `BF16` DeltaNet/QSA/embed, `T8` head, zero 4-bit), consolidated external `ple_ngram_bf16.safetensors` (`38.148 GiB`, `--ple-mode mmap` → `0.000 GiB` wired), `kv=q8`, `ctx=32768`, `--disable-vision`, and optional unmodified BF16 DFlash2 drafter (`0.49 GiB INT8`, taps `19,23,27,31,35`):

| Mode | Load Time | `phys_footprint` (peak) | Coding (`256` tok, `effort=off`) | Reasoning (`256` tok, `effort=low`, `think=31`) | Long Prompt (`1,882` p-tok + `128` gen) | DFlash2 Acceptance |
|---|---:|---:|---:|---:|---:|---|
| **Raw (`--no-drafter`)** | `5.1s` (`3.5s` upload) | **`28.62 GiB`** (`28.62`) | **`53.3 tok/s`** (`18.77 ms/tok`) | **`53.4 tok/s`** (`18.72 ms/tok`) | Prefill **`2,668 tok/s`** (`705.4 ms`, cold PLE) · Dec **`52.6 tok/s`** | — |
| **+ DFlash2 (`INT8` drafter)** | `5.0s` (`4.2s` upload) | **`29.27 GiB`** (`29.28`) | **`98.0 tok/s`** (`5.95` tok/rd) | **`77.1 tok/s`** (`5.82` tok/rd) | Prefill **`3,753 tok/s`** (`501.4 ms`, warm PLE) · Dec **`65.9 tok/s`** | **`71.1%`** coding (`212/298`) · **`70.6%`** reasoning (`211/299`) · `48.8%` summary (`98/201`) |

*Note:* The synthetic `HRNAX-Q1` benchmark models `T8` DeltaNet (`15.87 ms`, `63.0 tok/s`), whereas the shipped `Q1-128G-final` pack keeps all `30` DeltaNet layers in `BF16` for near-lossless fidelity (`+0.94 GiB` weights) and runs real `mmap` BF16 PLE disk lookups (`18.72 ms/tok` raw → **`53.4 tok/s`**; **`98.0 tok/s`** with DFlash2).

---

## 4. Q7-3 Engineering & Fusion Architecture Summary

1. **`hrnax-v6` End-to-End Wiring (`admit.rs`, `bill.rs`, `weights_hrnax.rs`, `gpu_weights.rs`, `moe.rs`):**
   - Admits `hrnax-v6` (`model_family: "qwen4"`) alongside BF16 and MLX affine packs, validating per-layer `SplitT8T6T4` `[n8, n6, n4]` counts (both symmetric and asymmetric `gu`/`dn` splits), dense `T8`/`T6`/`T4`/`BF16`, `INT8 block_128` embeddings, `HrnaxZipfHead` (`248,320`, `softcap = 0.0`), and external Q8 PLE (`--ple-path`, `--ple-mode mmap`).
   - Full CPU `TwinModel` dequant oracle parity verified on both `Q1` and `S1` synthetic packs (`hrnax_parity.rs`: `Q1` `inc_vs_twin = 2.38e-3`, `kl = 4.75e-7`; `S1` `inc_vs_twin = 3.14e-3`, `kl = 3.49e-7` in `Elem::F32`; `kl ~ 2e-5`, `100%` argmax in default `Elem::BF16`).
2. **Default `Elem::BF16` Activation Stream (`model.rs`, `hc.rs`, `deltanet.rs`, `qsa.rs`, `moe.rs`, `ple.rs`):**
   - `Qwen4Model::load` / `load_arc` / `load_arc_with_vision` default to `act_dtype = Elem::BF16` (preserving `Qwen4LoadOpts` API compatibility; `load_with_act_dtype(..., Elem::F32)` retained for tight FP32-Twin unit tests).
   - Hot hidden/intermediate buffers (`H[8192]`, HC intermediates, DeltaNet `qkv/z/y`, QSA `q/gate`, MoE activations) run in `Elem::BF16`; numerically sensitive accumulators and state (DeltaNet `S`/`conv_state`/`q_norm`/`k_norm`/`decay`/`beta`, HC `inj_raw`, QSA softmax & `iqk`, router softmax & shared gate logit, final logits) stay strictly `Elem::F32`.
3. **2-Kernel Fused Hyper-Connections + Deferred Residual Writeback (`msl/qwen4_hc.metal`, `hc.rs`, `layer.rs`, `model.rs`):**
   - Collapses 6 HC kernels/block into `qwen4_hc_decode2_nd` + `qwen4_hc_decode2_u2` for `rows <= 16` with ping-pong `h_bufs[2]` and batch-lifetime `pending_resid` writeback folded into the next block's Pass 1. Cuts `81` HC blocks from `485 -> 162` dispatches/tok with `0` `[8192]` DRAM round-trips.
4. **Single-Dispatch Fused DeltaNet Decode (`msl/qwen4_deltanet.metal`, `deltanet.rs`):**
   - `qwen4_dn_decode_fused` (`rows <= 16`, `k_dim == 128`, `v_dim == 128`, `v_heads % k_heads == 0`, `1 <= conv_k <= 8`) assigns `1` TG (`256` threads) per `k_head`, giving exclusive, race-free ownership of all `q`/`k`/`v` `conv_state` channels while fusing conv1d+SiLU, L2-norm, decay/beta, coalesced `float4` `S` recurrence, gated RMSNorm, and `WRITE_REPLAY` DFlash2 rollback. Cuts `30` DeltaNet layers from `180 -> 30` non-matmul dispatches/tok.
5. **M5 NAX `gqa=8` 2-Term FP16 QSA Prefill + `chunk = 2048` (`msl/qwen4_qsa.metal`, `qsa.rs`, `model.rs`, `serve/src/qwen4.rs`):**
   - `qwen4_qsa_pack_q_gqa` + `qwen4_qsa_prefill_nax_{f16,q8}` (`HwClass::Nax`, `rows > 16`, `head_dim == 256`, `gqa ∈ {1,2,4,8}`, `TM = 32`, `TN = 32`, `NSG = 4`, `24.5 KiB` TG SRAM, 2-term FP16 `P`, fixed `base = 0, 32, 64, ...` for strict chunk invariance).
   - Default `max_chunk` / `QWEN4_MODEL_CHUNK` / `QWEN4_CORE_CHUNK` raised `512 -> 2048` with bounded mid-prefill command-buffer flush (`chunk = 2048` vs `512`: `0.0000e0` max-abs, `0.0000e0` KL).
6. **Optimized `--ple-mode mmap` (`ple.rs`):**
   - Unified `100%`-safe `FileExt::read_exact_at` (`pread`) backend (eliminating `MADV_SEQUENTIAL` read-ahead thrashing and page-table pressure), prefill `unique_misses` deduplication, multi-threaded `std::thread::scope` parallel `pread` (`>= 128` unique misses), and bounded `~100 MiB` lazily-grown CLOCK cache (`PleClockCache`). Verified bitwise identical to `PleMode::Resident`.
7. **Local Sealed BF16 Oracle Hook (`crates/serve/src/{evalcmd,qwen4,lib}.rs`):**
   - Added `hivengine qwen4-capture` (visible alias `capture`) and Qwen4 routing in `hivengine agree` supporting BF16, MLX, and `hrnax-v6` packs with `--ple-path` and `--ple-mode mmap`, writing atomic `hivengine-capture-v1` + optional `--top64-out` FP32 top-64 logits. Verified end-to-end by `serve::qwen4::tests::qwen4_capture_and_agree_roundtrip_bf16_and_hrnax_v6`.

---

## 5. Ranked Next-Wave Fusion Targets (Revealed by §2.3 Histogram)

Alongside the quiet-window timing measurements in §3, the exact 40-layer kernel histogram already identifies the largest remaining dispatch savings for a follow-up wave:

1. **Fold `hrnax_hfull_only` into `qwen4_hc_decode2_u2` (`-81` dispatches / `-81` barriers on `S1`, `-71` on `Q1`):** Every attention/DeltaNet/MoE block currently runs `hc_decode2_u2` → `hrnax_hfull_only[_multi]`. Emitting the rotated `F16` output directly from `hc_decode2_u2` removes nearly half of all remaining HR-NAX control launches.
2. **Fold `hrnax_hfull_only` into `qwen4_dn_decode_fused` (`-30`), `qwen4_qsa_split_combine` (`-10` on `S1`), and `qwen4_moe_swiglu_split` (`-40`):** Eliminates the remaining `80` standalone `hfull` launches (`S1`: `926 -> 765` dispatches/tok, bringing `HRNAX-S1` within `40` dispatches of pure `BF16`!).
3. **32 GiB `M=2048` Scratch Budget Tuning:** Flushing every `1` layer when `rows >= 1024` or lowering `S1-32G` auto-chunk to `1024` reduces `HRNAX` prefill peak `ScratchPool` from `2.00 GiB` to `~1.0 GiB` to fit comfortably inside P1's `1.20 GiB` scratch margin.

---

## 6. Autonomous Max-Perf Optimization Wave (`qwen4-maxperf`, `2026-12-05`)

Executed fully autonomously on quiet Apple M5 Max (`128 GiB`, `HwClass::Nax`, `580 GB/s` practical BW, `0` real model weight loads; `0` processes `> 2 GiB` other than idle `2.02 GiB` Chrome) following roofline-first one-lever-at-a-time hill-climbing (`ledger`: `/Users/inference/hive-exl3-data/runs/2026-12-05-qwen4-maxperf/`). Every single commit maintained strict lossless parity (`40L M=8 == M=1` bitwise **`0-ULP`** across all `1,986,560` logits × 4 profiles, `hrnax_parity` 3/3, `q6b_speed_parity` 3/3, `serve::qwen4_dflash2` 3/3, and full workspace `./check.sh`).

### 6.1 Quiet-Window 40L Synthetic Results: Baseline (`qwen4 @ ecbcb18`) vs. Final (`qwen4-maxperf`)

| Profile (`act=BF16, kv=Q8`) | `M=1` Dense wall / gpu (ms) | `M=1` Sparse (`ctx=4111`) wall / gpu (ms) | `M=8` Verify (`verify_chain_into`*) wall / gpu (ms/rd) | `M=512` Prefill wall (ms / `p-tok/s`) | `M=2048` Prefill wall (ms / `p-tok/s`) | `M=2048` Peak `ScratchPool` (`structural`) |
|---|---|---|---|---|---|---|
| **`HRNAX-S1`** Base → **Final** | `14.46 / 13.46` → **`10.22 / 9.21`** (`97.8 / 108.6 t/s`, **`1.42×`**) | `14.78 / —` → **`10.54 / 9.54`** (`94.9 / 104.8 t/s`, **`1.40×`**) | `57.20 / 50.21` → **`20.31 / 19.09`** (**`2.82×`** wall / **`2.63×`** GPU) | `151.9` (`3,372`) → **`129.8`** (**`3,944`**, `1.17×`) | `430.9` (`4,753`) → **`333.5`** (**`6,142`**, **`1.29×`**) | `2,050.2` → **`1,102.6 MiB`** (`-46.2%`, `< 1.20 GiB` S1 cap!) |
| **`HRNAX-Q1`** (`T8` DN) Base → **Final** | `15.59 / 14.61` → **`11.40 / 10.40`** (`87.7 / 96.2 t/s`, **`1.37×`**) | `16.02 / —` → **`12.50 / 10.73`** (`80.0 / 93.2 t/s`) | `58.69 / 51.94` → **`26.85† / 20.41`** (**`2.54×`** GPU) | `199.3` (`2,569`) → **`175.8`** (**`2,912`**, `1.13×`) | `460.3` (`4,449`) → **`363.0`** (**`5,642`**, **`1.27×`**) | `2,050.2` → **`1,102.6 MiB`** (`-46.2%`) |
| **`HRNAX-Q1-Final`** (Shipped `BF16` DN) Base → **Final** | `17.07 / 16.14` → **`12.86 / 11.93`** (`77.8 / 83.8 t/s`, **`1.33×`**) | `17.47 / —` → **`13.16 / 12.17`** (`76.0 / 82.2 t/s`, **`1.33×`**) | `59.65 / 53.28` → **`22.57 / 21.47`** (**`2.64×`** wall / **`2.48×`** GPU) | `198.2` (`2,583`) → **`176.1`** (**`2,907`**, `1.13×`) | `456.5` (`4,486`) → **`360.2`** (**`5,686`**, **`1.27×`**) | `2,050.2` → **`1,102.6 MiB`** (`-46.2%`) |
| **`BF16 + Q7`** Base → **Final** | `19.83 / 19.03` → **`15.85 / 14.90`** (`63.1 / 67.1 t/s`, **`1.25×`**) | `21.09 / —` → **`16.13 / 15.20`** (`62.0 / 65.8 t/s`, **`1.31×`**) | `74.87 / 68.05` → **`43.53† / 36.78`** (**`1.85×`** GPU) | `377.5` (`1,356`) → **`343.2`** (**`1,492`**, `1.10×`) | `730.5` (`2,803`) → **`615.4`** (**`3,328`**, **`1.19×`**) | `783.0` → `1,098.1 MiB` (`1` flush vs `19`) |

*\*`verify_chain_into` (used by `--serve`) reuses the pre-allocated `63.11 MiB` recurrent snapshot (`22.57 ms` Q1-Final / `20.31 ms` S1). †Allocating `verify_chain` in `decode_audit` also dropped `59.65 -> 27.83 ms` (`Q1-Final`) and `57.20 -> 25.62 ms` (`S1`).*

### 6.2 Synthetic 40L Qwen4 + 5L DFlash2 Full-Round Audit (`decode_audit::synthetic_40l_qwen4_dflash2_round_audit`, 0 real weights)

Exact `RadixArk/Qwen4-35B-A3B-Dflash2` drafter geometry (`5L`, `H=2048`, `I=6144`, `16Q/2KV×128`, `window=2048`, `block_size=8`, `m=7`, `taps=[19,23,27,31,35]`, `ring=261`):

| Configuration | `snapshot` (`63.11 MiB`) | `draft` (`m=7`) wall / gpu (`block + readout`) | `verify_chain_into` (`M=8`) wall / gpu | `commit_with_ring` (`keep=5` / `keep=8`) | **Full Round (async pipelined, `keep=5`)** | Projected tok/s (`@5.0 / @5.5 / @6.0` tok/rd) |
|---|---|---|---|---|---|---|
| **`HRNAX-Q1-Final` + `Bf16` DFlash2** | `0.43 / 0.24 ms` (`552 GB/s`) | `2.95 / 2.64 ms` (`1.57 + 1.07`) | `22.60 / 21.43 ms` | `1.02 / 0.29 ms` | **`24.46 ms/rd`** | `204.4 / 224.8 / 245.3 tok/s` |
| **`HRNAX-Q1-Final` + `Int8` DFlash2** | `0.43 / 0.24 ms` (`552 GB/s`) | `2.64 / 2.32 ms` (`1.25 + 1.07`) | `22.57 / 21.47 ms` | `0.95 / 0.26 ms` | **`24.22 ms/rd`** | **`206.5 / 227.1 / 247.8 tok/s`** |
| **`HRNAX-S1` + `Int8` DFlash2** | `0.45 / 0.24 ms` (`552 GB/s`) | `2.48 / 2.17 ms` (`1.24 + 0.93`) | `20.31 / 19.09 ms` | `0.93 / 0.25 ms` | **`19.81 ms/rd`** | **`252.4 / 277.6 / 302.9 tok/s`** |

*Live real-silicon verification (`2026-12-05`, owner `"go"` window):* Measured on quiet M5 Max with `/Users/inference/hive-exl3-data/builds/hivengine-qwen4-maxperf-fbd345a` (`qwen4 @ fbd345a`) on real `qwen4-35b-a3b-hrnax-q1-final` + `ple_ngram_bf16.safetensors` (`--ple-mode mmap`, `32K` Q8 KV, `--disable-vision`) using the exact §3.1 prompt suite (**5/5 outputs SHA-256 bit-identical between raw and DFlash2**):

| Mode (`Q1-128G-final` + `mmap` BF16 PLE) | `phys_footprint` (peak) | Coding (`256` tok, `effort=off`) | Reasoning (`256` tok, `effort=low`, `think=28`) | Long (`1,882` p-tok + `128` gen) | DFlash2 Acceptance |
|---|---:|---|---|---|---|
| **Raw (`--no-drafter`)** `17e6a5f` → **`fbd345a`** | `28.62` → **`28.50 GiB`** | `53.3` → **`68.6 tok/s`** (`14.57 ms/t`, **`1.29×`**) | `53.4` → **`69.7 tok/s`** (`14.35 ms/t`, **`1.31×`**) | Prefill **`5,489 p-tok/s`** (`342.8 ms` warm, `2,415` cold) · Dec **`75.5 tok/s`** warm (`69.1` cold) | — |
| **+ DFlash2 (`INT8`)** `17e6a5f` → **`fbd345a`** | `29.28` → **`29.16 GiB`** | `98.0` → **`216.4 tok/s`** (`5.82` tok/rd, `26.9 ms/rd`, **`2.21×`**) | `77.1` → **`231.9 tok/s`** (`6.10` tok/rd, `26.3 ms/rd`, **`3.01×`**) | Prefill **`5,273 p-tok/s`** (`356.9 ms` warm, `4,639` cold) · Dec **`174.1 tok/s`** warm (`105.7` cold, **`2.64×`**) | **`69.2%`** coding (`211/305`) · **`73.2%`** reasoning (`213/291`) · `49.7%` summary (`98/197`) |

### 6.3 Accepted Optimization Levers (`qwen4-maxperf`, 8 Accepted / 2 Reverted)

1. **Exp 1c — Hybrid Vectorized HC Decode/Verify (`qwen4_hc.metal`, `hc.rs`):** `M=1` 2-kernel `vec<HT,4>` (`HC_DECODE2_ND` + `HC_DECODE2_U2`) + `M>=2` L2-hot 3-kernel (`HC_RESID_NORM` + `HC_DOWN_SILU` + `HC_U2_HN`), eliminating `65×` duplicate RMSNorm and runtime-indexed register spills (`HC 81 blk`: `M=1` `4.26 -> 1.50 ms`, `M=8` `22.80 -> 2.25 ms`, **`10.1×`**).
2. **Exp 2a — 48/128/32-TG DeltaNet Decode/Verify (`qwen4_deltanet.metal`, `deltanet.rs`):** Replaced 16-TG spilling `DN_DECODE_FUSED` with 48-TG `DN_DECODE_PREP` → 128-TG 16-reg `DN_RECURRENCE_VEC4` → 32-TG `DN_RMSNORM_GATED` (`M=8` DeltaNet core `3.19 -> 1.75 ms`).
3. **Exp 3a — MoE Decode/Verify Fusions (`qwen4_moe.metal`, `moe.rs`, `hrnax-kernels/split.rs`):** Register-resident 1-exp `QWEN4_MOE_ROUTE_TOPK`, fused `QWEN4_MOE_SWIGLU_HFULL` (`-40` dispatches), and `routed_split_decode_slots_prerotated` + vectorized `QWEN4_MOE_COMBINE_F4` (`-40` dispatches).
4. **Exp 3b — QSA QKV Prep & Split-K (`qwen4_qsa.metal`, `qsa.rs`):** 18-TG fused `QWEN4_QSA_QKV_PREP_Q8` (single `cos/sin`), 16-TG `QSA_SPLIT_COMBINE`, single-split bypass for `ctx <= 128` (`-10` to `-20` dispatches).
5. **Exp 4 — Clean-Room Chunked WY Metal 4 NAX DeltaNet Prefill (`qwen4_deltanet.metal`, `deltanet.rs`):** `C=64` chunks (`DN_WY_PREP` zero-bank-conflict 6-stage in-place FP32 block-doubling triangular inverse, `DN_WY_SCAN` persistent FP32 `s_acc` cooperative tensor, `DN_WY_OUT` fused gated RMSNorm) + 8-row sliding-register `DN_CONV_SILU_V4` (`M=2048` DeltaNet core **`88.6 -> 40.6 ms`**, `2.18×`).
6. **Exp 5 — Native `int8_t` Metal 4 NAX QSA Q8 Prefill (`qwen4_qsa.metal`, `qsa.rs`):** Direct `matmul2d(half, int8_t)` (`60 TF` NAX, zero Q8→F16 dequant), folded `k/v` scales, 2× `32×128` `op_pv`, `32×64 NSG=4`, LPT reverse causal scheduling (`10L QSA_PREFILL_NAX_Q8`: **`35.1 -> 14.4 ms`**, `2.43×`).
7. **Exp 6a — Fused Metal 4 NAX HC Prefill (`qwen4_hc.metal`, `hc.rs`, `layer.rs`, `model.rs`):** In-place `HC_PREFILL_RESID_NORM` + fused `HC_DOWN_SILU_NAX` + fused `HC_UP_MIX_MEAN_NAX` + deferred post-attn/post-MLP writeback (`-323` dispatches, `-16 GB` DRAM; `HC 81 blk` `M=2048`: **`66.3 -> 43.9 ms`**, `88%` of roofline).
8. **Exp 6d — `LayerArena` MoE Prefill Scratch Reuse & Flush Reduction (`split.rs`, `moe.rs`, `model.rs`):** `routed_split_prefill_sorted_prerotated_in` + `flush_interval = Some(20)/None` (`19 -> 1` sync drains at `M=2048`, `0` at `M=512`; `-3.4` to `-9.0 ms` wall & peak `ScratchPool` cut **`2,290 -> 1,103 MiB`**).
9. **Exp 8a — `SplitT8T6T4` `M<=8` Bucket Register Cap (`split_t8_t6_t4_moe_bucket_row.metal`):** `R_CAP = 2` when `MAX_CNT <= 8` (`>99%` of active experts have `cnt <= 2` at `M=8, E=256`; `Q1-Final` `M=8` MoE `-0.57 ms`, strict `0-ULP`).
10. **Exp 8b — Async DFlash2 Commit-Draft Pipelining (`tentative.rs`, `serve/src/qwen4.rs`):** `commit_accepted_with_ring_async` overlapped with `dflash::GpuDrafter::draft_chain_into_after` (`-0.11` to `-0.50 ms/rd` wall across all configs).
11. **Rejected & Reverted (`ledger.jsonl`):** Exp 6b (`T6 TK=128`, `TM=16 NSG=2`, dual `op64/op8` in `HC_DOWN_SILU_NAX`: regressed `+3–16 ms`), Exp 6c (`HAS_T8/T6/T4` tier specialization + `MOE_ADD_SHARED_F4`: flat `<0.2%`).
