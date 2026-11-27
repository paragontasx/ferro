# HR-NAX Milestone H1.4 — Real Inkling 2 Mini Offline PTQ Results

2026-11-26. Verified offline post-training quantization (PTQ) results for **Inkling 2 Mini** (`thinkingmachines/Inkling-2-Mini`, `26.40B` total / `~5.4B` active across 48 looped visits) in `hrnax-v1` format (`DESIGN-hrnax.md`, `PLAN-hrnax-H1.md`), with **zero QAD post-training**.

All numbers below come directly from the saved H1.4 run reports (`h1_4_summary.json`, `candA_quantize.json`, `candB_quantize.json`, `candA_eval_kl.json`, `candB_eval_kl.json`) and `data/dataset_manifest.json`.

---

## 1. Run Conditions & Datasets (Verified)

- **Compute:** Google Colab `A100-SXM4-80GB` (public `thinkingmachines/Inkling-2-Mini` fetched with `token=False`).
- **Format (`hrnax-v1`):** per-row `F16` scale `s[n]`, 2-stage full-row orthogonal rotation `Q = (I_NB ⊗ H_128) · P · (I_NB ⊗ H_128)`, `F16` post-`rms_hfull` activations, SmoothQuant `alpha = 0.5` + deterministic `SplitMix64` signs, optimal Gaussian clip-ratio search, Cholesky-damped `f64` GPTQ error diffusion + outer scale refit.
- **Untouched native tensors:** input `embed` (`BF16`, `0.863 GiB`), vision tower `model.visual.*` (`BF16`, `0.593 GiB`, `HR-D5`), and all `783` plain trunk tensors (norms, convs, `attn_res`, cross-pass queries, loop controllers, router `gate`).
- **Calibration & sealed eval splits** (`seed = 20261125`, `seq_len = 512`, `min_tokens = 32`, `disjoint_verified = true`, Inkling `chat_template.jinja` across `reasoning_effort ∈ {0.00, 0.25, 0.50, 0.75, 0.99}`):
  - `calib_512.jsonl`: `512` sequences, **`186,685` tokens** (len `48–512`, mean `364.6`; `chat: 149`, `code: 47`, `math: 174`, `prose: 142`).
  - `sealed_256.jsonl`: `256` strictly disjoint sequences, **`101,452` tokens** (len `55–512`, mean `396.3`; `chat: 76`, `code: 14`, `math: 75`, `prose: 91`).
- **Calibration coverage (`448.6 s` / `7.5 min`):** **`0 / 3,072` experts below 64 hits** across all 24 layers. Minimum single-expert hit counts were `83` (L18) and `102` (L23); looped core layers `L06–L17` saw median hits of `14,585–30,158` per expert.

---

## 2. Candidate A vs Candidate B — Resident Budget & Sealed 256-Context KL

Both candidates passed `verify_hrnax_pack` (`ok = true`, `1,414` tensors, `0` missing, `0` unexpected, `0` shape/dtype mismatches, exact byte match to `crates/hrnax-ref::spec`). Whole-model KL was evaluated in exact `float64` over all **`101,452`** token positions of `sealed_256.jsonl` with `F16` post-`rms_hfull` activations (`eval_both_sec = 548.2 s`).

| Metric | **Candidate A (`all-T4` experts)** | **Candidate B (`--t8-layers 20,21,22,23`)** | Delta (`B` vs `A`) |
|---|---:|---:|---:|
| Attention & head tier | `T8` (`8.007 bpw`) | `T8` (`8.007 bpw`) | — |
| Expert tiers (`L0–19` / `L20–23`) | `T4` / `T4` (`4.007 bpw`) | `T4` / `T8` (`4.007 / 8.007 bpw`) | +4 layers `T8` |
| Shards (`≤ 5 GiB`) | `3` | `4` | +1 shard |
| **Resident size (exact)** | **`13.9842 GiB`** (`15,015,473,280 B`) | **`15.8827 GiB`** (`17,053,905,024 B`) | `+1.8984 GiB` |
| **Mean KL (nats, exact `f64`)** | **`0.048898`** | **`0.046418`** | `-0.002480` (`-5.1%`) |
| **p95 KL (nats)** | **`0.139526`** | **`0.120491`** | `-0.019035` (`-13.6%`) |
| Max KL (nats) | `14.3496` | `14.3065` | `-0.0431` |
| **Top-1 agreement (%)** | **`92.93%`** (`92.928%`) | **`93.35%`** (`93.349%`) | `+0.42 pp` |
| **Logit `rel_rms`** | **`0.09488`** | **`0.09055`** | `-4.6%` |
| Routed expert med `rel_rms` (`L0–19` NVFP4) | `0.11679` (max `0.14050` @ L19) | `0.11679` (identical) | `0` |
| Routed expert med `rel_rms` (`L20–23` MXFP8) | `0.13787` (max `0.15035` @ L21) | **`0.01043`** (max `0.01137` @ L21) | **`13.2×` lower** |
| Direct greedy canary (`19 × 23`) | `437<\|end_message\|>` `[92945, 200010]` | `437<\|end_message\|>` `[92945, 200010]` | exact native match |
| Quantize wall time (A100-80GB) | `2,929.1 s` *(pre-batching)* | `492.0 s` *(batched-32 GPU `f64` GPTQ)* | `~6×` faster |

### Exact Resident Byte Breakdown (`1,414` tensors)

| Component | Candidate A (bytes / GiB) | Candidate B (bytes / GiB) |
|---|---:|---:|
| Attention (`T8`) | `644,904,960 B` (`0.6006 GiB`) | `644,904,960 B` (`0.6006 GiB`) |
| Experts (`T4` / mixed `T4+T8`) | `12,266,090,496 B` (`11.4237 GiB`) | `14,304,522,240 B` (`13.3221 GiB`) |
| Output head `unembed` (`T8`) | `463,565,952 B` (`0.4317 GiB`) | `463,565,952 B` (`0.4317 GiB`) |
| Input `embed` (`BF16`) | `926,318,592 B` (`0.8627 GiB`) | `926,318,592 B` (`0.8627 GiB`) |
| Plain text trunk (`BF16` / `F32`) | `78,081,024 B` (`0.0727 GiB`) | `78,081,024 B` (`0.0727 GiB`) |
| Vision tower (`BF16`, `HR-D5`) | `636,512,256 B` (`0.5928 GiB`) | `636,512,256 B` (`0.5928 GiB`) |
| **Total** | **`15,015,473,280 B` (`13.9842 GiB`)** | **`17,053,905,024 B` (`15.8827 GiB`)** |

---

## 3. Per-Layer Routed-Token Expert Error (`sealed_256.jsonl`)

Every expert (`128 / 128` per layer) was active on the sealed eval set (`811,616` routed token-expert evaluations per non-looped layer; `2,434,848` per 3-pass looped core layer `L06–L17`).

| Layer | Source | Cand A (`T4`) med / p95 / worst `rel_rms` | Cand B tier & med / p95 / worst `rel_rms` |
|---:|---|---|---|
| `0` | `nvfp4` | `0.1140` / `0.1486` / `0.1591` (E39) | `T4` *(same)* |
| `1` | `nvfp4` | `0.1005` / `0.1433` / `0.1641` (E114) | `T4` *(same)* |
| `2` | `nvfp4` | `0.1057` / `0.1440` / `0.1584` (E16) | `T4` *(same)* |
| `3` | `nvfp4` | `0.1095` / `0.1463` / `0.1613` (E65) | `T4` *(same)* |
| `4` | `nvfp4` | `0.1141` / `0.1478` / `0.1638` (E57) | `T4` *(same)* |
| `5` | `nvfp4` | `0.0955` / `0.1234` / `0.1480` (E70) | `T4` *(same)* |
| `6–17` *(3× loop)* | `nvfp4` | `0.1019–0.1293` med / `0.1214–0.1479` p95 / `0.1853` worst (L14 E68) | `T4` *(same)* |
| `18` | `nvfp4` | `0.1253` / `0.1769` / `0.1997` (E78) | `T4` *(same)* |
| `19` | `nvfp4` | `0.1405` / `0.1737` / `0.2111` (E112) | `T4` *(same)* |
| `20` | `mxfp8` | `0.1459` / `0.1782` / `0.1977` (E38) | **`T8`:** `0.0110` / `0.0135` / `0.0149` (E38) |
| `21` | `mxfp8` | `0.1503` / `0.1897` / `0.2038` (E104) | **`T8`:** `0.0114` / `0.0143` / `0.0154` (E104) |
| `22` | `mxfp8` | `0.1351` / `0.1751` / `0.2149` (E9) | **`T8`:** `0.0102` / `0.0132` / `0.0163` (E9) |
| `23` | `mxfp8` | `0.1202` / `0.1542` / `0.1998` (E90) | **`T8`:** `0.0091` / `0.0117` / `0.0151` (E90) |

---

## 4. Inkling Structural Control Token Fidelity (`sealed_256.jsonl`)

All 6 Inkling structural boundary tokens showed low probability drift (`mean_prob_abs_err ≤ 6.7e-4`) and minimal KL contribution (`≤ 6.5e-4 nats`) even before QAD:

| Token | ID | Cand A `mean_prob_abs_err` / `kl_contrib` | Cand B `mean_prob_abs_err` / `kl_contrib` |
|---|---:|---:|---:|
| `<\|content_text\|>` | `200004` | `6.36e-5` / `+3.68e-5` | `4.86e-5` / `+4.21e-5` |
| `<\|content_model_end_sampling\|>` | `200006` | `1.08e-4` / `+8.37e-5` | `9.66e-5` / `+4.15e-5` |
| `<\|content_thinking\|>` | `200008` | `6.70e-4` / `+6.53e-4` | `6.48e-4` / `+5.82e-4` |
| `<\|end_message\|>` | `200010` | `1.00e-4` / `+1.65e-5` | `1.01e-4` / `+1.64e-5` |
| `<\|content_invoke_tool_json\|>` | `200049` | `2.14e-4` / `-6.16e-5` | `2.81e-4` / `-6.41e-5` |
| `<\|content_invoke_tool_text\|>` | `200057` | `6.74e-10` / `-9.49e-11` | `4.57e-10` / `+1.46e-12` |

---

## 5. Gate Verdict & Next Step (`H2` Direct-STE QAD)

1. **Candidate A (`13.984 GiB`) is the clear base for Milestone `H2` QAD.** Promoting the 4 native `MXFP8` layers (`L20–L23`) to `T8` (Candidate B) eliminates `13.2×` local error on those 4 layers, yet reduces whole-model sealed KL by only `5.1%` (`0.04890 → 0.04642 nats`) at the cost of `+1.90 GiB` resident RAM (`15.883 GiB`). The dominant source of PTQ drift (~95%) is the 20 `NVFP4 → T4` layers (especially the 3× looped core `L06–L17`).
2. **H1.4 engineering speedups backported to `tools/hrnax/`:** GPU-resident `FastInkling2GPU` forward and bit-exact batched-32 GPU FP64 GPTQ (`quantize_experts_batch_torch`) cut full-model quantization from `~49 min` down to `~8 min` on A100-80GB and power Stage 1 teacher caching in `H2`.
3. **Reusable H1.4 artifacts** (pinned by SHA-256): `sealed_256.jsonl` (`79aee380...`), `calib_512.jsonl` (`4e9a5d66...`), and `sealed_256_teacher_top64.npz` (`28b9b8de...`, `38 MiB`, `101,452 × 64` teacher top-64 log-probs + tail mass) are reused directly as the held-out live eval set during `H2` Direct-STE QAD.
