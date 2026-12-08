<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.png">
    <img src="assets/logo.png" alt="Ferro" width="420">
  </picture>
</p>

# Ferro

A clean-room **HR-NAX**, **EXL3/EXLR8**, and **BF16** inference engine in Rust and Metal for Apple Silicon (Metal 4 NAX
on Apple M5; automatic SIMD fallback on M1–M4). Ferro serves **Inkling 2 Mini** and **Qwen4-35B-A3B** with text, vision,
multi-slot batching, persistent disk prefix caching, a live `/dashboard`, and lossless **DFlash2** speculative decoding
as one static binary, `hivengine`.

- **Inkling 2 Mini — `HRNAX-S1` (speed-optimized):** [`paragonX/Inkling-2-Mini-HRNAX-S1`](https://huggingface.co/paragonX/Inkling-2-Mini-HRNAX-S1)
  (`13.787 GiB`, `hrnax-v4`, `4.49 bpw` effective): all-24 `T4` routed experts (`4.007 bpw`), all-24 `T8` attention,
  Zipf-split `16K T8 / 185K T4` unembed head (`-45.7%` head bytes/tok), and native `BF16` embeddings & vision tower
  (Apache-2.0). Fits `2 × 262K` full context under a `48 GiB` cap (`kv=f16`) or `~29.1 GiB` (`kv=q8`).
- **Inkling 2 Mini — `HRNAX-N1` (near-lossless):** [`paragonX/Inkling-2-Mini-HRNAX-N1`](https://huggingface.co/paragonX/Inkling-2-Mini-HRNAX-N1)
  (`17.754 GiB`, `hrnax-v3`, `5.78 bpw` effective): copies **95.3% of the official release's main weight bytes**
  (`98.2%` of parameters, `1,243` of `1,244` tensors) **bit-for-bit unchanged** from `thinkingmachines/Inkling-2-Mini`
  — native `NVFP4` routed experts (`L0–L19`), native `MXFP8` routed experts (`L20–L23`), all-24 `BF16` attention, `BF16`
  embeddings & vision tower, `T8` unembed (`99.88%` top-1, `0.000014` nats KL vs FP32; Apache-2.0).
- **Inkling 2 Mini drafter (optional):** [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2)
  (`0.923 GiB` BF16 → `0.560 GiB` with Ferro's default `INT8` load quant, placed in `<pack>/dflash2/`; Apache-2.0).
- **Qwen4-35B-A3B (`hrnax-v6`, `EXL3/EXLR8`, and `BF16`):** runs native [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)
  (`BF16`), experimental / work-in-progress `hrnax-v6` packs
  [`paragonX/Qwen4-35B-A3B-HRNAX-S1`](https://huggingface.co/paragonX/Qwen4-35B-A3B-HRNAX-S1) (`20.40 GiB` w/ 27L BF16
  ViT; `19.57 GiB` text) and [`paragonX/Qwen4-35B-A3B-HRNAX-Q1`](https://huggingface.co/paragonX/Qwen4-35B-A3B-HRNAX-Q1)
  (`28.67 GiB` w/ ViT; `27.84 GiB` text), and unmodified community `EXL3/EXLR8` packs such as
  [`vcruz305/Qwen4-35B-A3B-SAGE-REXL3-4.65bpw`](https://huggingface.co/vcruz305/Qwen4-35B-A3B-SAGE-REXL3-4.65bpw)
  (`K=2..8`), paired with zero-wired-RAM external `mmap` PLE (`--ple-mode mmap`) and optional
  [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (`INT8`, `+0.49 GiB`).
- **No weights are in this repository.** Every Metal kernel, CPU oracle, packer, and offline quantization/evaluation tool
  (`tools/hrnax/`) is built from scratch.

## Numbers

All benchmarks below were measured on real Apple Silicon with **lossless DFlash2 speculative decoding ON** (auto-quantized
to `INT8` on load; bit-exact output parity verified against un-drafted decoding on every configuration).

### Headline Snapshot (Apple M5 Max Mac Studio, 128 GiB, Metal 4 NAX, DFlash2 ON)

| Model & Pack | Quant per Part | Peak RAM (shape) | Decode (`DFlash2 ON`) | Cold / Warm Prefill | Multi-Slot (`DFlash2 ON`) |
|---|---|---:|---|---|---|
| **Qwen4-35B-A3B [`HRNAX-S1`](https://huggingface.co/paragonX/Qwen4-35B-A3B-HRNAX-S1)** *(`hrnax-v6`, experimental / WIP, `19.57 GiB` text)* | `4.45 bpw` MoE `[T8/T6/T4]` (`L38–39 ≥ T6`), `T8` DN/QSA, Zipf `16K/232K` head, `INT8` embed, `mmap` BF16 PLE, `kv=q8`, `act=bf16`, `I8` DF2 | **`20.89 GiB`** (`1×32K`) · `27.44 GiB` (`8×32K`) | **`257.1 tok/s`** reasoning · **`248.4 tok/s`** code (`T=0`) | **`4,778`** / **`5,670 tok/s`** (`1.88K`) | **`248.5 mean`** / **`386.0 peak tok/s`** (`8×32K` GPQA `77.8%`) |
| **Qwen4-35B-A3B [`HRNAX-Q1`](https://huggingface.co/paragonX/Qwen4-35B-A3B-HRNAX-Q1)** *(`hrnax-v6`, experimental / WIP, `27.84 GiB` text)* | `6.16 bpw` MoE `[20 T8, 236 T6, 0 T4]` (zero 4-bit), `BF16` DN/QSA/embed, `T8` head, `mmap` BF16 PLE, `kv=q8`, `act=bf16`, `I8` DF2 | **`29.16 GiB`** (`1×32K`) · `32.72 GiB` (`19K` disk cache) | **`231.9 tok/s`** reasoning · **`216.4 tok/s`** code (`T=0`) | **`4,639`** / **`5,273 tok/s`** (`1.88K`) · `3,457` (`19K`) | `0.11–0.15 s` `19K` disk prefix hit (**`38×–52×`** TTFT) |
| **Qwen4-35B-A3B `EXL3/EXLR8`** *(`vcruz305` `4.65 bpw` unmodified)* | Native `EXL3/EXLR8` `K=3..8` trunk+MoE (`--exl3-unpack-trunk off`), `mmap` BF16 PLE, `kv=q8`, `act=bf16`, `I8` DF2 | **`22.08 GiB`** (`1×32K`) | **`140.5 tok/s`** reasoning · **`104.3 tok/s`** code (`T=0`) | **`2,072`** cold (`3.63K`) / **`1,888`** warm (`1.58K` new) | `5/5` bit-exact SHA parity |
| **Qwen4-35B-A3B `BF16`** *(`Qwen/Qwen4-35B-A3B` + `27L` ViT)* | Native `BF16` weights + `27L` `BF16` ViT, `mmap` lossless `Q8` PLE (`19.37 GiB` disk, `0` wired), `kv=q8`, `I8` DF2 | **`67.35 GiB`** (`1×16K` + ViT) | **`125.9 tok/s`** reasoning · **`87.7 tok/s`** code (`T=0`) | **`1,232 tok/s`** (`6.38K`) · **`0.37 s`** Vision TTFT | `6/6` exact parity (`Q8 == BF16` PLE) |
| **Inkling 2 Mini `HRNAX-S1`** *(`paragonX`, `hrnax-v4`, `13.79 GiB`)* | `4.49 bpw`: all-24 `T4` MoE, all-24 `T8` attn, Zipf `16K/185K` head, `BF16` embed+ViT, `kv=f16/q8`, `act=f16`, `I8` DF2 | **`29.06 GiB`** (`2×262K` `q8`) · **`37.56 GiB`** (`2×262K` `f16`) · `45.71 GiB` (`4×262K` `q8`) | **`179.1`** math / **`171.9`** code (`0K`, `T=0`, `f16`) · **`154.2`** think (`T=1`) · **`112.4`** @ `131K` (`q8`) | **`3,576 / 3,671`** (`4K`) · **`3,510 / 3,673`** (`16K`) · **`2,276 / 2,325 tok/s`** (`131K`, `q8`, `2K/4K` chunk) | **`254.2 agg`** (`8×64K` `f16`) · **`236.0 agg`** (`8×262K = 2.1M` ctx, `q8`, `60.65 GiB`) |
| **Inkling 2 Mini `HRNAX-N1`** *(`paragonX`, `hrnax-v3`, `17.75 GiB`)* | `5.78 bpw`: native `NVFP4`/`MXFP8` MoE, `BF16` attn/embed/ViT, `T8` head, `kv=q8/f16/f32`, `act=f32`, DF2 | **`31.23 GiB`** (`2×262K` `q8`) · `39.19 GiB` (`f16`) · `57.57 GiB` (`f32`) | **`127.9–140.9`** (`0K`, `T=0`) · **`82.4`** @ `196K` (`f16`) · **`78.9 tok/s`** @ `196K` (`q8`) | **`2,188`** (`3.3K`) · **`2,116`** (`25.5K`) · **`1,248 tok/s`** (`196K`, `q8`) | **`200.6 agg`** (`8×64K` `f16`, `47.54 GiB`) |

---

### Inkling 2 Mini

#### 1. `HRNAX-S1` Prefill & Deep-Context Sweep (`4 × 262,144`, `kv=q8, act=f16`, M5 Max Studio, DFlash2 ON)

Measured on [`paragonX/Inkling-2-Mini-HRNAX-S1`](https://huggingface.co/paragonX/Inkling-2-Mini-HRNAX-S1) (`hrnax-v4`,
all-24 `T4` experts, all-24 `T8` attn, Zipf `16K T8 / 185K T4` head, `BF16` embed + vision) on Apple M5 Max (`128 GiB`)
with `perf-pass` (`fc61ea9`, merged to `main`), `kv=q8`, `act=f16`, INT8 DFlash2 + `64K` hot vocab:

| Metric (`4 × 262,144`, `kv=q8, act=f16`, DFlash2 ON) | `--prefill-chunk 2048` *(default)* | `--prefill-chunk 4096` |
|---|---:|---:|
| **Preflight bill / peak `phys_footprint`** | `45.97 GiB` / **`45.71 GiB`** | `47.97 GiB` / **`48.11 GiB`** |
| **Boot time / `spec-cal` (`draft / v1 / v8 / v16`)** | `7.18 s` · **`1.94 / 10.80 / 19.99 / 29.11 ms`** | `4.63 s` · `1.98 / 10.86 / 20.13 / 29.26 ms` |
| **Cold prefill `4K` (`~4.1K` tok)** | **`3,576.3 tok/s`** (`1.16 s`) | **`3,671.2 tok/s`** (`1.13 s`) |
| **Cold prefill `16K` (`~16.3K` tok)** | **`3,510.2 tok/s`** (`4.66 s`) | **`3,672.8 tok/s`** (`4.45 s`) |
| **Cold prefill `32K` (`~32.6K` tok)** | **`3,302.3 tok/s`** (`9.89 s`) | **`3,395.2 tok/s`** (`9.62 s`) |
| **Cold prefill `64K` (`~65.3K` tok)** | **`2,866.7 tok/s`** (`22.74 s`) | **`2,941.6 tok/s`** (`22.18 s`) |
| **Cold prefill `131K` (`~130.4K` tok)** | **`2,276.2 tok/s`** (`57.26 s`) | **`2,325.4 tok/s`** (`56.07 s`) |
| **Deep `131K` decode (`T = 0.0` / `T = 0.9`)** | **`112.4 tok/s`** (`4.20 tok/r`) / **`84.9 tok/s`** (`3.32 tok/r`) | `106.8` (`4.06 tok/r`) / `67.7 tok/s` |
| **`0K` 4-slot concurrent decode** | **`176.4 agg tok/s`** (`18.09 ms/rd`) | `157.5 agg tok/s` (`18.74 ms/rd`) |
| **`W4` lossless speculative identity** | **PASS (`3/3`)** | **PASS (`3/3`)** |

*Metal 4 `perf-pass` stack: fused `Q8` `kv_conv_put` (`-32` dispatches/`-24` barriers/step), native `int8_t` NAX2 Q8
prefill (`Q_SPLIT=false`, `2` MMAs/tile), F16 MoE prefill intermediates (`-7.25 GB` DRAM per `2K` chunk), DFlash2
Head-NAX, and 2-stage split-commit decode overlap — lifting `131K` `kv=q8` prefill by `+25.4%` (`71.9 s → 57.3 s`) and
`131K` decode by `+17.6%` (`95.6 → 112.4 tok/s`).*

#### 2. `HRNAX-S1` vs `HRNAX-N1` at `2 × 262,144` & `196K` Deep Context (M5 Max Studio, DFlash2 ON)

Measured on Apple M5 Max (`128 GiB`) over direct loopback with `hivengine` (`hrnax-speed @ 65b3543` & `concur-q8-cache @ b4673fa`
merged to `main`; `HRNAX-N1` `kv=f32` from `9cb3deb`):

| Metric (`2 × 262,144`, DFlash2 ON) | `HRNAX-S1` (`kv=f16, act=f16`, `48GB` cap) | `HRNAX-S1` (`kv=q8, act=f16`) | `HRNAX-N1` (`kv=f16, act=f32`) | `HRNAX-N1` (`kv=q8, act=f32`) | `HRNAX-N1` (`kv=f32, act=f32`) |
|---|---:|---:|---:|---:|---:|
| **Preflight bill / ready `phys_footprint`** | `37.71 GiB` / **`35.10 GiB`** | — / **`29.06 GiB`** | `43.04 GiB` / **`39.19 GiB`** | — / **`31.23 GiB`** | `61.27 GiB` / **`57.57 GiB`** |
| **Agree vs PyTorch FP32 (`868` pos)** | `97.47%` · `0.0108` KLD | `97.24%` · `0.0106` KLD | `99.31%` · `0.0010` KLD | `98.96%` · `0.0014` KLD | **`99.88%`** · **`0.0000`** KLD |
| **`0K` decode (`T = 0.0`, math / code)** | **`179.1`** / **`171.9 tok/s`** | — | `134.1` / `135.6 tok/s` | — | `127.9–140.9 tok/s` |
| **`0K` decode (`T = 1.0`, think)** | **`154.2 tok/s`** | — | `92.3–96.5 tok/s` | — | `100.8–129.0 tok/s` |
| **`0K` 2-slot `pair` (`T = 1.0, p = 0.95`)** | **`134.7 agg tok/s`** (`136.7 sum`) | **`139.0–186.7 agg`** | `74.7 agg tok/s` | — | `94.4 agg tok/s` |
| **Cold prefill (`3.3K` / `25.5K` / `196K`)** | `3,188` / `3,021` / **`1,433 tok/s`** | **`3,249`** / **`3,049`** / **`1,438 tok/s`** | `2,118` / `1,969` / `1,153 tok/s` | `2,188` / `2,116` / **`1,248 tok/s`** | `1,998` / `1,828` / `959 tok/s` |
| **Deep `196K` decode (`T=1,p=.95` / `greedy`)** | `64.9` / **`78.7 tok/s`** | **`76.0`** / **`81.0 tok/s`** | `77.7` / **`82.4 tok/s`** | — / **`78.9 tok/s`** | `47.1` / `58.0 tok/s` |
| **`196K` 2-slot `pair`** | `56.5 agg` (**`72.0 sum`**) | — | — | — | `43.2 agg` (`22.4 + 20.8`) |
| **`W4` lossless identity & 0-ULP checks** | **PASS (`4/4`)** | **PASS (`4/4`)** | **PASS (`4/4`)** | **PASS (`4/4`)** | **PASS (`4/4`)** |

#### 3. High Concurrency (`C = 1..8`) & Prefix Caching (M5 Max Studio, DFlash2 ON)

Measured on Apple M5 Max (`128 GiB`, `concur-q8-cache` merged to `main`: hybrid SIMD/NAX `M=17..64` batched decode,
batched DFlash2 `C=2..8`, and 2-region shared-prefix KV):

| Workload (M5 Max `128 GiB`, DFlash2 INT8 ON) | `C = 1` | `C = 2` | `C = 4` | `C = 6` | `C = 8` | Memory & Notes |
|---|---:|---:|---:|---:|---:|---|
| **`HRNAX-S1` `8 × 64K` `kv=f16, act=f16`** | `129.2` | `154.4` | `187.6` | `211.3` | **`254.2 agg`** (`293.6 sum`) | `43.64 GiB` ready (`3.41–3.45 tok/rd`) |
| **`HRNAX-S1` `8 × 262K` `kv=q8, act=f16` (`2.1M` ctx)** | `121.5` | `180.1` | `198.7` | `236.2` | **`236.0 agg`** (`260.3 sum`) | **`60.65 GiB`** resident for 8 full 256K slots |
| **`HRNAX-N1` `8 × 64K` `kv=f16, act=f32`** | `112.0` | — | `154.4` | — | **`200.6 agg`** (`220.2 sum`) | `47.54 GiB` ready |
| **`HRNAX-S1` shared-prefix `8 × 48K` `kv=f16`** | `111.2` | — | `141.6` | — | **`187.4 agg`** | KV growth only **`+233 MiB`** across 8 slots |
| **`HRNAX-N1` shared-prefix `8 × 48K` `kv=f16`** | `98.6` | — | `126.8` | — | **`157.2 agg`** | KV growth only **`+855 MiB`** across 8 slots |
| **Disk prefix restore (`20,468` tok across restart)** | — | — | — | — | — | `f16`: `6.64 → 1.64 s` (**`4.06×`**) · `q8`: `6.72 → 1.64 s` (**`4.09×`**, exact SHA-256) |

#### 4. Downstream Paired Eval (`Inspect AI`, M5 Max Studio, DFlash2 ON)

Run with `inspect_ai` (`--reasoning-effort medium`, `T = 0`, `max_tokens = 16384`, `epochs = 1`):

| Benchmark | `HRNAX-S1` (`kv=q8, act=f16`) | `HRNAX-N1` (`kv=f16, act=f32`) | Speedup (`S1` vs `N1`) | Sample Agreement |
|---|---:|---:|---:|---:|
| **GPQA Diamond** (`n = 198`) | **`75.8%`** (`150/198`, `55m 59s`) | `70.7%` (`140/198`, `1h 15m 41s`) | **`1.35×`** | `87.9%` |
| **MMMU Multiple Choice** (`n = 56`, CS+Math) | **`87.5%`** (`49/56`, `10m 37s`) | `83.9%` (`47/56`, `11m 42s`) | **`1.10×`** | `96.4%` |
| **BFCL Tool Use** (`n = 150`, py/live/mult) | `69.3%` (`104/150`, `3m 05s`) | **`72.7%`** (`109/150`, `2m 47s`) | `0.90×` | `91.3%` |
| **InfiniteBench LongBook** (`n = 30`, `~118K`) | **`63.3%`** (`19/30`, `44m 08s`) | **`63.3%`** (`19/30`, `59m 51s`) | **`1.36×`** | **`100.0%`** (`30/30`) |

#### 5. Studio vs MacBook Pro Baseline (`HRNAX-N1`, `2 × 131,072`, `kv=f32, act=f32`, DFlash2 ON)

Measured on [`paragonX/Inkling-2-Mini-HRNAX-N1`](https://huggingface.co/paragonX/Inkling-2-Mini-HRNAX-N1) (`0.5.0`,
`c40bd09`) over direct loopback at identical `2 × 131,072` `kv=f32, act=f32` (`43.825 GiB` bill before `CKPT_KEEP=6`;
median of 3 runs, `1,024` generated tokens, `T = 1.0` uses `top_p = 0.95, top_k = 20`):

| Workload (`HRNAX-N1`, `kv=f32, act=f32`, DFlash2 ON) | Apple M5 Max Mac Studio (`128 GiB`) | Apple M5 Pro MacBook Pro (`20-GPU, 64 GiB`) |
|---|---:|---:|
| **Boot (cold / warm cache)** | `12.2 s` (`9.4 s` upload + `2.52 s` warm-up) | `17.3 s` (`4.1 s` upload + `12.94 s` warm-up; warm `5.9 s`) |
| **Ready / post-25K `phys_footprint`** | **`39.93 GiB`** / `42.70 GiB` | **`39.84 GiB`** / `42.64 GiB` |
| **Prefill (`3.3K` / `25.5K` tokens)** | **`2,031.5`** / **`1,753.6 tok/s`** | **`959.0`** / **`812.6 tok/s`** |
| **`1024²` image TTFT / decode** | **`0.893 s`** (`802.3 tok/s`) / **`101.5 tok/s`** | **`1.791 s`** (`400.3 tok/s`) / **`62.6 tok/s`** |
| **DFlash2 `T = 0.0`, code / prose (`1024` tok)** | **`126.1`** (peak `140.9`) / **`107.0 tok/s`** | **`83.0`** / **`70.0 tok/s`** |
| **DFlash2 `T = 0.0`, 2-stream `pair` (`2×1024`)** | **`101.2 agg`** (`102.5 sum`) | **`63.7 agg`** (`64.8 sum`, peak `70.2`) |
| **DFlash2 `T = 1.0`, canary / code / prose** | **`138.2`** / **`127.5`** / **`97.2 tok/s`** | **`83.9`** / **`73.2`** / **`58.9 tok/s`** |
| **DFlash2 `T = 1.0`, 2-stream `pair` (`2×1024`)** | **`84.4 agg`** (`84.9 sum`) | **`55.6 agg`** (`58.2 sum`) |
| **Disk prefix cache (`4,428` tok restart)** | **`3.094 → 0.267 s` (`11.57×` TTFT)** | **`5.827 → 0.334 s` (`17.42×` TTFT)** |

---

### Qwen4-35B-A3B

#### 1. Single-Stream Performance Across Formats (Apple M5 Max Studio, 128 GiB, Metal 4 NAX, DFlash2 INT8 ON)

Qwen4-35B-A3B (`40` layers: `30L` GatedDeltaNet + `10L` QSA sparse attention + `256` experts `top-k=8` +
Hyper-Connections + external `mmap` PLE + `27L` Vision) measured on Apple M5 Max (`128 GiB`) with `kv=q8`, `act=bf16`,
zero-wired-RAM `--ple-mode mmap`, and lossless [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
(`INT8`, `+0.49 GiB`):

| Metric (M5 Max `128 GiB`, `kv=q8`, `mmap` PLE, DFlash2 INT8 ON) | [`HRNAX-S1`](https://huggingface.co/paragonX/Qwen4-35B-A3B-HRNAX-S1) *(`hrnax-v6`, experimental / WIP, `19.57 GiB` text)* | [`HRNAX-Q1`](https://huggingface.co/paragonX/Qwen4-35B-A3B-HRNAX-Q1) *(`hrnax-v6`, experimental / WIP, `27.84 GiB` text)* | `EXL3/EXLR8 4.65bpw` *(`vcruz305` unmodified)* | `BF16` *(`Qwen/Qwen4-35B-A3B` + `27L` ViT)* |
|---|---|---|---|---|
| **Quant per part** | `4.453 bpw` MoE (`L0–37 [T8/T6/T4]`, `L38–39 ≥ T6`), `T8` DN/QSA, Zipf `16K/232K` head, `INT8` embed, `mmap` BF16 PLE | `6.160 bpw` MoE (`[20 T8, 236 T6, 0 T4]`, zero 4-bit), `BF16` DN/QSA/embed, `T8` head, `mmap` BF16 PLE | Native `EXL3/EXLR8` `K=3..8` trunk+MoE (`--exl3-unpack-trunk off`), `mmap` BF16 PLE | Native `BF16` weights + `27L` `BF16` ViT, `mmap` lossless `Q8` PLE (`19.37 GiB` disk) |
| **Peak `phys_footprint`** | **`20.89 GiB`** (`1×32K`) | **`29.16 GiB`** (`1×32K`) | **`22.08 GiB`** (`1×32K`, `0.70 GiB` scratch) | **`67.35 GiB`** (`1×16K` + ViT) |
| **Reasoning decode (`T = 0`)** | **`257.1 tok/s`** (`5.67 tok/rd`, `67.3%` acc) | **`231.9 tok/s`** (`6.10 tok/rd`, `73.2%` acc) | **`140.5 tok/s`** (`72.4%` acc) | **`125.9 tok/s`** (`6.75 tok/rd`) |
| **Coding decode (`256` tok, `T = 0`)** | **`248.4 tok/s`** (`5.82 tok/rd`, `69.2%` acc) | **`216.4 tok/s`** (`5.82 tok/rd`, `69.2%` acc) | **`104.3 tok/s`** (`50.0%` acc) | **`87.7 tok/s`** (`4.71 tok/rd`) |
| **Cold prefill** | **`4,778 tok/s`** (`1.88K`, `394 ms`) | **`4,639 tok/s`** (`1.88K`) | **`2,072 tok/s`** (`3.63K`, `1.75 s`, `3.2×` NAX) | **`1,232 tok/s`** (`6.38K`, `5.18 s`) |
| **Warm-PLE prefill** | **`5,670 tok/s`** (`1.88K`, `332 ms`) | **`5,273 tok/s`** (`1.88K`, `357 ms`) | **`1,888 tok/s`** (`1.58K` uncached, `0.84 s`) | — |
| **Long-prompt decode** | **`170.0` cold / `179.7 tok/s` warm** (`1.88K`) | **`174.1 tok/s`** warm (`1.88K`, `4.41 tok/rd`) | **`58.0` cold / `61.8 tok/s` warm** (`3.63K`) | **`57.9 tok/s`** (`6.38K` sparse QSA) |
| **Lossless DFlash2 parity (`on == off`)** | **`5/5` bit-exact SHA-256** | **`5/5` bit-exact SHA-256** | **`5/5` bit-exact SHA-12** | **`6/6` exact (`Q8 == BF16` PLE)** |

*Qwen4 Metal 4 NAX stack: clean-room Chunked WY Metal 4 NAX DeltaNet prefill (`2.18×`), native `int8_t` NAX QSA Q8
prefill (`60 TF`, `2.43×`), fused vectorized Hyper-Connections (`10.1×` at `M=8`), zero-divergence `SplitT8T6T4` MoE
(`525–540 GB/s`), parallel `pread` `mmap` PLE (`>= 4` misses across 8 workers, `0 GiB` wired), async commit-draft
pipelining, and clean-room `EXL3/EXLR8` (`K=2..8`) with Metal 4 NAX bucketed MoE prefill and Split-K decode.*

#### 2. Multi-Slot Batching, Hybrid Disk Prefix Cache (`PL-1f`), & Downstream Quality (M5 Max Studio, DFlash2 ON)

- **Live 8-slot batched decode (`HR-NAX S1`, `8 × 32K`, `kv=q8`, `main @ 63ca148`, GPQA Diamond `n = 198`, `effort=high`):**
  - **`248.5 tok/s` mean** (`p50 246.2`, `p90 294.7`, **peak `386.0 tok/s`**), **`27.44 GiB`** peak RAM (`1.63×` round
    speedup over serialized). Throughput stayed flat across total KV depth (`247.4 → 249.9 tok/s` up to `60K+` KV).
  - Synthetic 40L batched DFlash2 scaling (`HR-NAX S1`, `keep=4`, `@5.5 tok/rd`): `B=1 266.7 → B=2 372.1 → B=4 406.4 →`
    **`B=8 559.2 tok/s`** (`0-ULP` slot-permutation invariant).
- **Hybrid DeltaNet + PLE + QSA disk prefix caching (`PL-1f`, `HR-NAX Q1`, `main @ 51d090b`, `--prefix-cache-disk 20GB`,
  `0 B` host-RAM pool, `32.72 GiB` footprint):**
  - `19.0K` prompt cold: `5.75 s` TTFT (`3,457 tok/s` prefill, zero cold overhead).
  - Exact repeat (`99.9%` cached): **`0.150 s` TTFT (`38×` faster)**.
  - Branch rewind (`73 MiB` disk restore, `99.9%` cached): **`0.111 s` TTFT (`52×` faster)**.
- **Downstream quality (`Inspect AI`, `HR-NAX S1`, `T = 0`, `max_tokens = 16384`, DFlash2 INT8 ON):**
  - **GPQA Diamond (`n = 198`, `effort=high`):** **`77.8%`** (`154/198`, `0` loops, `60m 16s`, `27.44 GiB` peak).
  - **BFCL Tool Use (`n = 150`, `effort=low`, `4 × 32K`):** **`75.3%`** (`113/150`, `0` loops/truncations, `1m 58s`,
    `22.48 GiB` peak).
- **Fidelity (`HR-NAX Q1` vs BF16 oracle):** `95.89%` top-1 / `0.0126` KL on 53 plain-continuation blind sequences
  (`27,136` tokens); `0.000000` Gate G2 export delta.

---

## Deployment

Requires an Apple Silicon Mac (Apple M5 with macOS 26+ / Metal 4 NAX recommended; M1–M4 supported via `HwClass::Simd`
fallback), Rust `1.98+` (`cargo`), and the Hugging Face CLI (`hf`).

### 1. Build `hivengine`

```bash
cargo build --release -p serve --bin hivengine
```

The static binary is at `target/release/hivengine`.

### 2. Serve Inkling 2 Mini (`HRNAX-S1` recommended, or `HRNAX-N1`)

```bash
# Download HRNAX-S1 (13.79 GiB; swap in paragonX/Inkling-2-Mini-HRNAX-N1 for near-lossless 17.75 GiB)
hf download paragonX/Inkling-2-Mini-HRNAX-S1 --local-dir ./Inkling-2-Mini-HRNAX-S1

# Optional: download the DFlash2 speculative drafter into <pack>/dflash2/
# (auto-quantized to INT8 on load by default: +0.56 GiB)
hf download incoai/Inkling-2-Mini-DFlash2 --local-dir ./Inkling-2-Mini-HRNAX-S1/dflash2

# Verify pack checksums
(cd ./Inkling-2-Mini-HRNAX-S1 && shasum -a 256 -c SHA256SUMS.txt)

# Preflight memory check (nothing loaded)
target/release/hivengine preflight \
  --model ./Inkling-2-Mini-HRNAX-S1 \
  --ctx-size 262144 --slots 2 --kv-dtype q8 --act-dtype f16 \
  --max-resident-mem 36GB

# Start the OpenAI-compatible server
target/release/hivengine --serve \
  --model ./Inkling-2-Mini-HRNAX-S1 \
  --host 127.0.0.1 --port 18650 \
  --ctx-size 262144 --max-concurrent 2 \
  --kv-dtype q8 --act-dtype f16 \
  --max-resident-mem 36GB \
  --prefix-cache-disk 16GB
```

*(For `HRNAX-N1` default FP32 KV + FP32 activations at `2 × 131,072`, pass `--ctx-size 131072 --max-resident-mem 48GB`;
add `--kv-dtype f16` or `--kv-dtype q8` for lower memory and faster deep context.)*

### 3. Serve Qwen4-35B-A3B (`hrnax-v6`, `EXL3/EXLR8`, or `BF16`)

```bash
# Option A: Experimental / work-in-progress HR-NAX pack (S1: 20.40 GiB; or Q1: 28.67 GiB)
hf download paragonX/Qwen4-35B-A3B-HRNAX-S1 --local-dir ./Qwen4-35B-A3B-HRNAX-S1
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ./Qwen4-35B-A3B-HRNAX-S1/dflash2

# Option B: Unmodified community EXL3/EXLR8 pack + DFlash2 drafter
# hf download vcruz305/Qwen4-35B-A3B-SAGE-REXL3-4.65bpw --local-dir ./Qwen4-REXL3-4.65bpw
# hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ./Qwen4-REXL3-4.65bpw/dflash2

# Extract a standalone external PLE table once from Qwen/Qwen4-35B-A3B (lossless Q8 ~19.4 GiB or BF16 ~38.1 GiB)
python3 tools/hrnax/qwen4_pack_ple.py \
  --input ./Qwen4-35B-A3B --output ./ple_ngram_q8.safetensors --dtype q8

# Serve HR-NAX S1 (0 GiB wired RAM for mmap PLE; add --exl3-unpack-trunk off for EXL3 packs)
target/release/hivengine --serve \
  --model ./Qwen4-35B-A3B-HRNAX-S1 \
  --ple-path ./ple_ngram_q8.safetensors --ple-mode mmap \
  --host 127.0.0.1 --port 18650 \
  --ctx-size 32768 --max-concurrent 4 \
  --kv-dtype q8 --max-resident-mem 32GB \
  --prefix-cache-disk 20GB
```

*(Note: [`paragonX/Qwen4-35B-A3B-HRNAX-S1`](https://huggingface.co/paragonX/Qwen4-35B-A3B-HRNAX-S1) and
[`paragonX/Qwen4-35B-A3B-HRNAX-Q1`](https://huggingface.co/paragonX/Qwen4-35B-A3B-HRNAX-Q1) are experimental / work in
progress. Point `--model` directly at `./Qwen4-35B-A3B` for native `BF16`, or at `./Qwen4-REXL3-4.65bpw` with
`--exl3-unpack-trunk off` for EXL3/EXLR8. Pass `--disable-vision` to skip vision tower weights.)*

### Useful Flags

- `--ctx-size <N>`: maximum tokens per concurrent slot (up to `1048576`).
- `--max-concurrent <S>`: number of concurrent request slots billed and allocated (`1..=64`).
- `--max-resident-mem <SIZE>`: hard cap checked against the exact preflight memory bill before loading.
- `--kv-dtype f32|f16|q8|bf16` (`fp16` accepted as alias for `f16`) and `--act-dtype f32|f16`: select KV and activation
  precision (`q8` cuts `2 × 262K` KV in half vs `f16` with `98.96%` top-1 on `HRNAX-N1` and `97.24%` on `HRNAX-S1`).
- `--prefill-chunk 2048|4096`: idle prefill chunk size (default `2048`; `4096` adds `+2%–4.6%` prefill speed on Inkling
  for `+2 GiB` scratch).
- `--drafter-dtype i8|bf16` / `--no-drafter`: DFlash2 precision (default `i8`; disable globally with `--no-drafter` or
  per request with `"enable_drafter": false`).
- `--ple-path <PATH>` / `--ple-mode mmap|resident`: Qwen4 external PLE table (`mmap` bills `0 GiB` wired RAM with
  parallel `pread` + bounded CLOCK cache).
- `--exl3-unpack-trunk auto|bf16|off`: EXL3/EXLR8 dense trunk policy (`off` keeps dense trunk quantized for minimum RAM
  and fastest Split-K decode).
- `--prefix-cache-disk <N>GB` / `--prefix-cache-disk-dir <PATH>`: CRC-32C verified persistent checkpoint cache on disk
  (supports both Inkling 2 Mini and Qwen4 hybrid DeltaNet+PLE+QSA with `0 B` host-RAM pool).
- `--api-key-env <VAR>`: require `Authorization: Bearer <token>` using the secret in `$VAR` (required for non-loopback
  `--host`; optional on loopback).

### 4. Query the Server & Offline CLI

```bash
# Health, Prometheus metrics, and live dashboard (http://127.0.0.1:18650/dashboard; see docs/dashboard.md)
curl -s http://127.0.0.1:18650/health
curl -s http://127.0.0.1:18650/metrics

# Chat completion
curl -s http://127.0.0.1:18650/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Inkling-2-Mini-HRNAX-S1",
    "messages": [{"role": "user", "content": "What is 19 * 23? Reply with just the number."}],
    "temperature": 0.0,
    "max_tokens": 128
  }'

# Offline pack admission (header-only), load verification, and canaries
PACK=./Inkling-2-Mini-HRNAX-S1
target/release/hivengine admit "$PACK"
target/release/hivengine load --model "$PACK" --ctx-size 8192 --max-resident-mem 32GB
target/release/hivengine generate --model "$PACK" --canary --max-new 1024 --ctx-size 8192 --chunk 2048 --max-resident-mem 32GB
```

## What is Supported

- **Inkling 2 Mini (`hrnax-v1/v3/v4`).** Looped 24-layer / 48-visit forward, native `NVFP4`/`MXFP8` and `T4`/`T8`
  routed MoE, `BF16`/`T8`/`T4` attention, Zipf `T8/T4` unembed head, `BF16` vision tower (PNG/JPEG/WebP `data:` URLs,
  byte-exact against Pillow), 2-region shared-prefix KV, min-gap disk checkpoints, and `C=1..8` hybrid SIMD/NAX batching.
- **Qwen4-35B-A3B (`BF16`, `hrnax-v6`, `EXL3/EXLR8`).** 30L GatedDeltaNet (Chunked WY NAX prefill + fused decode) + 10L
  QSA sparse attention (`int8_t` NAX prefill) + 81 fused Hyper-Connection blocks + 256-expert `SplitT8T6T4` / `EXL3`
  `K=2..8` MoE + 27L `BF16` Vision + zero-wired-RAM `mmap` PLE + multi-slot batched decode/verify + `PL-1f` hybrid disk
  prefix caching.
- **Lossless DFlash2 speculative decoding.** Auto-enabled when `<pack>/dflash2/` is present and valid (`INT8` by
  default); tree/chain verification commits only target-equivalent tokens (`on == off` bit-exact SHA verified) with a
  per-request fallback gate.
- **OpenAI-compatible serving & observability.** Chat completions, reasoning (`reasoning_effort`), schema-typed tool
  calls, streaming SSE, `/metrics` (Prometheus), `/dashboard` + `/stats`, and built-in macOS Ferro menu bar.

## The Memory Bill

`hivengine preflight` prints every byte before allocating GPU memory. Representative shapes with INT8 DFlash2 ON:

| Model & Pack | Shape & Precision | GPU Weights | KV + Rec/Ckpts | Scratch + Safety | Total Billed | Measured M5 Max Ready / Peak |
|---|---|---:|---:|---:|---:|---:|
| **Inkling 2 Mini `HRNAX-S1`** | `2 × 262K`, `kv=f16, act=f16` | `14.36 GiB` *(text+ViT+DF2)* | `18.86 GiB` | `4.50 GiB` | **`37.71 GiB`** | `35.10` / **`37.56 GiB`** |
| **Inkling 2 Mini `HRNAX-S1`** | `2 × 262K`, `kv=q8, act=f16` | `14.36 GiB` | — | — | — | **`29.06 GiB`** ready |
| **Inkling 2 Mini `HRNAX-S1`** | `4 × 262K`, `kv=q8, act=f16` | `14.36 GiB` | — | `3.50 GiB` scratch | **`45.97 GiB`** | `45.39` / **`45.71 GiB`** |
| **Inkling 2 Mini `HRNAX-N1`** | `2 × 262K`, `kv=f32 / f16`, `act=f32` | `18.69 GiB` *(BF16 DF2)* | `37.08 / 18.86 GiB` | `5.50 GiB` | **`61.27 / 43.04 GiB`** | **`57.57 / 39.19 GiB`** |
| **Qwen4-35B-A3B `HR-NAX S1`** | `1 × 128K`, `kv=q8`, `mmap` PLE (+ViT+DF2) | `20.80 GiB` | `1.47 GiB` | `1.30 GiB` | **`23.57 GiB`** | `20.89 GiB` *(text `1×32K`)* / `27.44 GiB` *(`8×32K`)* |
| **Qwen4-35B-A3B `HR-NAX Q1`** | `1 × 1M`, `kv=q8`, `mmap` PLE (+ViT+DF2) | `29.14 GiB` | `10.90 GiB` | `2.50 GiB` | **`42.54 GiB`** | `29.16 GiB` *(text `1×32K`)* |
| **Qwen4-35B-A3B `EXL3 4.65bpw`** | `1 × 32K`, `kv=q8`, `mmap` PLE, `unpack=off` | — | — | `0.70 GiB` | — | **`22.08 GiB`** peak |

## Crates

| crate | job | GPU? |
|---|---|---|
| `safetensors-mmap` | Minimal mmap safetensors header & shard reader (`Shard`, `Dtype`, `TensorMeta`, `PackError`) and test shard writer. | no |
| `hrnax-format` | Read and admit `hrnax-v1/v3/v4/v6` packs (`T4/T6/T8`, native `NVFP4/MXFP8`, Zipf heads, `SplitT8T6T4`, `int8_embed`) by mmap with exact billing. | no |
| `hrnax-ref` | CPU reference decoders, Hadamard rotation, `T6` `4b+2b`, `NVFP4/MXFP8` exact f64 decoders, and manifest oracles. | no |
| `exl3-format`, `exl3-ref`, `exl3-kernels` | Clean-room `EXL3/EXLR8` (`K=2..8`) safetensors admission, CPU reference oracle, and Metal 4 NAX bucketed MoE prefill + Split-K decode kernels. | ref/fmt no · kernels yes |
| `gpu-rt` | Minimal GPU runtime behind a `Backend` trait: buffers, pipeline cache, command batching with byte-range barrier tracking, memory accounting (Metal 4 NAX + SIMD fallback). | yes |
| `hrnax-kernels` | Clean-room Metal NAX/SIMD kernels for `hrnax-v1/v3/v4/v6` (`T4/T6/T8`, `SplitT8T6T4`, `NVFP4/MXFP8`, `BF16` attention, Zipf heads, F32/F16/Q8 paths). | yes |
| `ops` | Generic GPU operations with CPU twins: matmul, norms, activations, conv1d, gather, depth attention, L2 clip, softcap, top-k, argmax, sort, cast. | yes |
| `model-common` | Shared model pieces: weight source, uploader, plain/BF16/HR-NAX linears, sigmoid router, and fused `router_topk_bucket` planner. | yes |
| `model-inkling2` | Inkling 2 Mini: looped 48-visit forward, `BF16`/`F16`/`Q8`/`F32` K/V stores, 2-region shared prefix & min-gap checkpoints, vision tower, Pillow-exact preprocessing. | yes |
| `model-qwen4` | Qwen4-35B-A3B: 30L GatedDeltaNet (Chunked WY NAX), 10L QSA (`int8_t` NAX), fused Hyper-Connections, `SplitT8T6T4`/`EXL3`/`BF16` MoE, 27L vision, `mmap` PLE, multi-slot batching, `PL-1f` prefix caching. | yes |
| `dflash` | DFlash2 block/chain drafter (Inkling 2 Mini & Qwen4): admission, `INT8`/`BF16` load, GPU forward, batched drafting, draft tree, prompt lookup, per-request gate. | yes |
| `chat` | GPU-free serving logic: request validation, Jinja chat templates, output state machine (reasoning, answer, schema-typed tool calls), sampler. | no |
| `hrnax-eval` | Capture reader/writer (`hivengine-capture-v1`), KLD / top-k / rel-RMS metrics, agreement verdicts. | no |
| `model-embeddinggemma2`, `audio-dsp`, `voice-ear-vad`, `speech-conformer`, `tts-*` | Native Metal embeddings (`EmbeddingGemma 2`) and audio/speech crates (VAD, Parakeet TDT STT, Kokoro / Qwen3-TTS / Drama 3 TTS). | yes |
| `serve` | `hivengine`: `--serve` (OpenAI-compatible HTTP on `axum`, scheduler & multi-slot batching, persistent disk prefix cache, `/dashboard`, Prometheus metrics, macOS menu bar) and offline CLI (`admit`, `preflight`, `load`, `generate`, `agree`, `qwen4-capture`). | yes |

## Offline Packer & PTQ/QAD Toolkit (`tools/hrnax/`)

`tools/hrnax/` contains the stdlib-only `hrnax-v3` native packer (`tools/hrnax/native_pack.py`), Qwen4 lossless external
PLE packer (`tools/hrnax/qwen4_pack_ple.py`), and from-scratch Python offline PTQ, calibration, KL evaluation,
layer-sensitivity planner, and Direct-STE QAD / Step-3A toolkits for Inkling 2 Mini (`hrnax-v1/v4`) and Qwen4-35B-A3B
(`hrnax-v6`). Core rotation, packing, and decoders are cross-verified byte-for-byte against `crates/hrnax-ref`
(`tools/hrnax/tests/test_oracle_parity.py`). See [`tools/hrnax/README.md`](tools/hrnax/README.md).

## Development & Verification

```bash
./check.sh
```

Runs `cargo fmt --check`, `cargo clippy -D warnings` across all feature sets, Python unit suites (`ei_bench`,
`e4_conformance`, and `tools/hrnax/tests`), and the full Rust test suite including end-to-end toy `hrnax-v1/v3/v4/v6`
and `EXL3/EXLR8` parity, `preflight`, `load`, `generate`, vision, disk prefix cache, DFlash2 drafted-vs-plain identity,
and HTTP conformance.

## Documents

| doc | what |
|---|---|
| [`docs/HRNAX-V3-format.md`](docs/HRNAX-V3-format.md) | `hrnax-v3` pack format specification (native NVFP4/MXFP8 experts + BF16 attention) |
| [`docs/HRNAX-V4-format.md`](docs/HRNAX-V4-format.md) | `hrnax-v4` pack format specification (`T4` attention + Zipf `T8/T4` unembed head) |
| [`docs/HRNAX-V6-format.md`](docs/HRNAX-V6-format.md) | `hrnax-v6` pack format specification (`T6` `4b+2b`, `SplitT8T6T4`, `int8_embed`, Qwen4) |
| [`docs/HRNAX-SPEED-audit.md`](docs/HRNAX-SPEED-audit.md) | Inkling 2 Mini 48-visit Metal decode & dispatch audit on Apple M5 Max |
| [`docs/HRNAX-QWEN4-G0.md`](docs/HRNAX-QWEN4-G0.md) | Gate G0 `hrnax-v6` (`T6` + `SplitT8T6T4`) M5 Max microbenchmark results |
| [`docs/QWEN4-SPEED-audit.md`](docs/QWEN4-SPEED-audit.md) | Qwen4-35B-A3B 40-layer fusion, `qwen4-maxperf`, and live M5 Max silicon audit |
| [`docs/HRNAX-N0-gate.md`](docs/HRNAX-N0-gate.md) | Gate N0 native NVFP4/MXFP8 & BF16 attention silicon microbenchmark results on M5 Max |
| [`docs/HRNAX-H0-gate.md`](docs/HRNAX-H0-gate.md) | Gate 0 silicon microbenchmark results on M5 Max (root-causing block-break exits) |
| [`docs/HRNAX-H0b-gate.md`](docs/HRNAX-H0b-gate.md) | Gate 0b per-row scaling (`s[n]`) + full-row Hadamard rotation silicon results on M5 Max |
| [`docs/HRNAX-H1-ptq.md`](docs/HRNAX-H1-ptq.md) | Offline PTQ calibration and sealed 256-context KL results on Inkling 2 Mini |
| [`docs/dashboard.md`](docs/dashboard.md) | Built-in live `/dashboard` and `/stats` telemetry reference |
| [`docs/inkling2-forward-notes.md`](docs/inkling2-forward-notes.md) | Inkling 2 text forward verified line by line against `mlx-lm` |
| [`docs/dflash2-notes.md`](docs/dflash2-notes.md) | Exact forward specification of `Inkling-2-Mini-DFlash2` |

Licence: MIT (see [`LICENSE`](LICENSE)). Third-party credits are in [`NOTICE`](NOTICE).
