# `hrnax-v6` Format Specification (`T6`, Contiguous `split_t8_t6_t4`, `int8_embed`, `model_family`)

`format_version: 6` extends `hrnax-v1 / v3 / v4` as a strict, backwards-compatible superset designed for Qwen4-35B-A3B (`Q1-128G` & `S1-32G`) and future Ferro models without changing any `v1 / v3 / v4` admission rule or breaking existing Inkling 2 Mini packs.

## 1. New Capabilities

### 1.1 Tier `T6` (`4b + 2b`, 64 Mid-Riser Levels `[-32..31]`)
- **Exact math (`crates/hrnax-ref/src/quant.rs`):**
  - Per-row `F16` scale `s[n] > 0`, mid-riser dequant `w_rot_q[n, k] = s[n] * (q6[n, k] + 0.5)`.
  - `q6 ∈ [-32, 31]` splits as **`q6 = 4 * q_hi + q_lo`**:
    - `q_hi = div_euclid(q6, 4) ∈ [-8, 7]` (signed 4-bit two's complement, `pack_i4_le`, `U8`, 2 weights/byte).
    - `q_lo = rem_euclid(q6, 4) ∈ [0, 3]` (unsigned 2-bit residue, `pack_u2_le`, `U8`, 4 weights/byte).
  - Exact storage: `0.75 B/weight` (`0.50` hi + `0.25` lo), `28.8 dB` SQNR (`3.85%` RMS, `-91.8%` MSE vs `T4`), **zero LUTs**.
  - Exact Metal `int8` unpack: `int8_t q6 = (q_hi << 2) | int8_t(q_lo)` (2 ops, zero 2-bit sign extension), feeding Metal 4 NAX `matmul2d` directly and reusing the shared `c[m] = 0.5 * sum_k x_rot[m, k]` scalar.
- **Dense `T6` tensor names:** `<base>.hrq_w_hi` (`U8 [N, K/2]`), `<base>.hrq_w_lo` (`U8 [N, K/4]`), `<base>.hrq_s` (`F16 [N]`), `<base>.hrq_su` (or shared `su`, `F16 [K]`).

### 1.2 Contiguous Per-Expert Mixed Precision (`split_t8_t6_t4`)
- Pack-time permutation sorts each layer's `E` experts descending by precision tier:
  - `[0 .. n8)` → `T8` (`hrq_w_t8`, `I8 [n8, N, K]`, omitted if `n8 == 0`)
  - `[n8 .. n8 + n6)` → `T6` (`hrq_w_t6_hi`, `U8 [n6, N, K/2]` + `hrq_w_t6_lo`, `U8 [n6, N, K/4]`, omitted if `n6 == 0`)
  - `[n8 + n6 .. E)` → `T4` (`hrq_w_t4`, `U8 [n4, N, K/2]`, omitted if `n4 == 0`)
- The **exact same expert permutation** is applied to `mlp.gate.weight` (router rows), contiguous `hrq_s` (`F16 [E, N]`), and per-expert `down.hrq_su` (`F16 [E, I]`).
- Declared in `quantization_config` via:
  - Symmetric: `"expert_tier_counts": [[n8, n6, n4], ...]` (one triple per layer; all layers must sum to the same `E > 0`).
  - Optional asymmetric: `"expert_gu_tier_counts"` + `"expert_dn_tier_counts"` (when `gate_up` and `down` use different tier splits).
- Zero runtime indirection and zero warp divergence: per-expert dispatch branches uniformly on `e < n8`, `e < n8 + n6`, else `T4`.

### 1.3 Non-Rotated Block-128 `INT8` Input Embedding (`int8_embed: true`)
- Admitted on `format_version: 6` (`v1/v3/v4` continue to refuse with `UnsupportedInt8Embed`).
- Tensor pair: `<embed_base>.weight_i8` (`I8 [V, H]`, `H % 128 == 0`) + `<embed_base>.scales_f16` (`F16 [V, H/128]`, finite `> 0`), mid-riser `w_hat = s * (q + 0.5)` matching `tools/hrnax/quant.py::quantize_embed_int8_np`.
- On Qwen4-35B-A3B (`V = 248,320`, `H = 2048`): `516,505,600 B` (`0.481 GiB`) vs BF16 `1,017,118,720 B` (`0.947 GiB`), saving **`-0.466 GiB`** RAM.

### 1.4 Model-Agnostic Admission (`model_family`) & `BF16` Activations
- `"model_family": "qwen4" | "inkling2"` (defaults to `"inkling2"` when omitted).
- `"act_dtype": "bfloat16" | "float16"` (`hrnax_hfull_only_row` natively accepts `bfloat16_t` and writes `F16` rotated activations for `T4/T6/T8`).
- `"kv_dtype"` optionally admits `"q8"` alongside `"f16" | "bf16" | "f32"`.
- `"shared_expert_tier": "t8" | "bf16"` and `"ple_format": "external_q8_mmap"` document Qwen4's shared expert and external lossless `ple_ngram_q8.safetensors` (`19.372 GiB`, `0 GiB` wired RAM under `--ple-mode mmap`).

## 2. Verified Qwen4-35B-A3B Exact GPU-Resident Byte Budgets (`hrnax-ref`)

Verified in `crates/hrnax-ref/src/spec.rs::qwen4_35b_a3b_v6_exact_resident_byte_budgets` (external `ple_ngram_q8.safetensors` = `0 GiB` GPU wired):

| SKU | MoE Counts `[n8, n6, n4]` | Attention | Head / Embed | Text Core | +27L BF16 ViT | +I8 DFlash2 |
|---|---|---|---|---:|---:|---:|
| **`Q1-128G`** *(T8 DN)* | `40L × [20, 236, 0]` (`6.16 bpw`) | `BF16` QSA · `T8` DN | `T8` / `BF16` | `~26.88 GiB` | `~27.71 GiB` | `~28.09 GiB` |
| **`Q1-128G`** *(BF16 DN)* | `40L × [20, 236, 0]` (`6.16 bpw`) | `BF16` QSA · `BF16` DN | `T8` / `BF16` | `~27.82 GiB` | `~28.65 GiB` | `~29.03 GiB` |
| **`S1-32G`** *(tail-safe)* | `L0–37 [8, 28, 220]`, `L38–39 [16, 240, 0]` (`4.44 bpw`) | `T8` QSA · `T8` DN | `Zipf 16K/232K` / `INT8` | `~19.55 GiB` | `~20.38 GiB` | `~20.76 GiB` |
