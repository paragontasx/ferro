# HRNAX CPTC `S1-DL1-Max` (`qwen4-35b-a3b-dl1-s1-max`) Verification Receipt

**Date:** 2026-12-07 / 2026-12-08
**Worktree / Branch:** `hive-exl3-cptc-c0` (`cptc-c0`)
**Staged binary:** `/Users/inference/hive-exl3-data/builds/hivengine-cptc-dl1-ferro` (4-tier `[T8, T6, dl1_4b, dl1_3b]`)
**Pack:** `/Users/inference/hive-exl3-data/packs/qwen4-35b-a3b-dl1-s1-max` (`hrnax-v6`, `t4_codec = dl1_4b`, `t3_codec = dl1_3b`)

Same byte budget as `S1-32G` / `S1-DL1`: `19.565 GiB` pack, `16.700 GiB` MoE, `4.4533 bpw`. Only the weights and
scales changed (better allocation + 80 steps of scale/norm-only QAD). Nothing weight-derived is committed.

---

## 1. Pack

| Item | Value |
| --- | --- |
| Format | `hrnax-v6`, 6 shards, `1,812` tensors, core `19.56 GiB` |
| Experts | 4-tier per layer (`expert_gu_tier_counts` / `expert_dn_tier_counts`), `dl1_4b` + `dl1_3b` |
| Head / attn / shared | `zipf_t8_t4` (`head_t8_rows = 16384`), attn all `t8`, shared expert `t8` |
| PLE | external BF16 `38.15 GiB`, `mmap` |
| Drafter | DFlash2 INT8 `0.49 GiB` via `<pack>/dflash2` symlink |
| Integrity | `shasum -a 256 -c SHA256SUMS.txt` 13/13 OK on the Mac copy |

Transfer note: the first Drive folder download delivered Round 1's shard 1 (`5d691fc7…`) next to Round 2's
shards 2-6. Round 2 shard 1 (`a6f7bfd8…bd119e`) was re-staged in a fresh Drive folder and re-downloaded; all 13
files then verified.

---

## 2. Cook and QAD (Colab A100-SXM4-40GB, `sealed_clean_256`, `official_jinja`, `ple_bf16`)

Corpora: `calib_1024` and `sealed_clean_256` are disjoint (`disjoint_verified: true`). BF16 teacher on
`sealed_clean_256`: CE `2.9631`, PPL `19.357`.

### RTN allocation A/B

| Arm | KL | med KL | Top-1 |
| --- | ---: | ---: | ---: |
| `arm_a_legacy` | 0.119472 | 0.010490 | 89.04% |
| `arm_b_norm_dn0697` | 0.109569 | 0.008786 | 89.60% |
| `arm_c_norm_dn0697_early01` (winner) | 0.108156 | 0.008986 | 89.73% |

### Stages (blind `sealed_clean_256`)

| Stage | KL | med KL | Top-1 | PPL | Gate G2 |
| --- | ---: | ---: | ---: | ---: | --- |
| 40-layer PTQ (`lookahead=10, passes=3, cd_iters=2`) | 0.094474 | 0.007979 | 90.06% | 19.363 | n/a |
| QAD Round 1 (48 steps, best step 32) | 0.081949 | n/a | 90.08% | n/a | `max_logit_delta = 0`, `bake_in_kl_delta = 0` |
| **QAD Round 2 (+32 steps, best step 32/32)** | **0.079355** (-16.0% vs PTQ) | **0.004707** (-41.0%) | **90.25%** | **19.189** (BF16 19.357) | `0.000000` / `0.000000` |

Per-domain (Round 2): code `94.50%`, math `93.07%`, chat `92.84%`, prose `88.61%`, tool `84.93%`
(tool KL `0.18786`, 51.8% of total KL).

**The 95% Top-1 target was not reached** on this mixed set. Scale/norm-only QAD cut KL by 16% but moved Top-1 by
only +0.19 pp. Further gains need weight-level changes (see Open levers).

Reference (different corpus, not comparable): `S1-DL1` `--no-t5` on the older `sealed_256`: KL `0.142098`, Top-1 `87.98%`.

---

## 3. Ferro admission, preflight and live serve (Apple M5 Max, 128 GiB)

- `admit`: `ADMITTED`, `arch qwen4_moe`, `experts hrnax_split_t8_t6_dl1_4b_dl1_3b`, 1812 tensors.
- `preflight` (`kv=q8`, `ple=mmap`, `ctx=32768`): `PREFLIGHT OK`.
  - 1 slot: `21.163 GiB` raw, `21.822 GiB` with DFlash2.
  - 8 slots + DFlash2: `25.111 GiB`.

Live `--serve 127.0.0.1:18421`, greedy `T=0`, `seed=42` (`2026-12-08-qwen4-s1-dl1-max-eval`):

| Prompt | Raw | + DFlash2 |
| --- | ---: | ---: |
| Footprint | `20.35 GiB` | `20.98 GiB` |
| Canary (`19*23`) | `437` | `437` |
| Python 256 | `84.9 tok/s` | `130.8 tok/s` |
| Reasoning low | `85.3 tok/s` | `208.8 tok/s` |
| Long 1.9K cold | `85.4 tok/s` | `97.1 tok/s` |
| Long 1.9K warm | `87.2 tok/s` | `100.8 tok/s` |

- **Parity:** 5/5 SHA-256 bit-identical between Raw and +DFlash2; cold == warm in both modes.
- **Prefill** (derived as `wall - gen/decode`, 1,914 tokens, `cached=0`): about `4,465 - 5,340 tok/s` steady
  state; the first big prefill after load was about `1,020 tok/s`.

---

## 4. Stage 1 benchmarks (Inspect AI, M5 Max, `2026-12-08-qwen4-s1-dl1-max-stage1`)

Server: `--max-concurrent 8`, `kv=q8`, `ctx=32768`, DFlash2 INT8, peak `phys_footprint 24.69 GiB`
(bill `25.11 GiB`). Other apps were open on the machine.

| Benchmark | `S1-DL1-Max` | `S1-32G-final` | Delta |
| --- | ---: | ---: | ---: |
| BFCL 150 (`simple_python`, `live_simple`, `multiple`; effort low) | **76.0%** (114/150, stderr 3.5%) | 75.3% (113/150) | +0.7 pp (1 sample) |
| GPQA Diamond 198 (effort high, `max_tokens 16384`) | **77.27%** (153/198, stderr 2.99%) | 77.78% (154/198) | -0.5 pp (1 sample) |

Both deltas are one sample, well inside the stderr. This is parity, not an improvement.

- **BFCL:** `149` tool_calls, `1` stop, `0` length, `0` errors, wall `1m32s`, `13,671` output tokens (`4,312` reasoning).
- **GPQA:** wall `48m46s` (`S1-32G-final`: `60m16s`), `0` errors, `25` max_tokens truncations (0/25 correct, 1 shows a
  repeating tail), `153/173 = 88.4%` on non-truncated. Output `823,931` tokens (`91.3%` reasoning; mean `4,161`,
  median `1,074`). Aggregate `281.6 tok/s` (8 slots); per-request decode mean `40.0`, p50 `37.8`, p90 `52.6` tok/s.
  DFlash2 cumulative `3.52 tok/round` (`11,726` accepted / `32,592` drafted over `4,657` rounds).
- Inkling references (effort medium, from earlier receipts): Speed v1 BFCL `69.3%` / GPQA `75.8%`; N1 `72.7%` / `70.7%`.

---

## 5. Open levers toward 95% Top-1 (not done)

1. Surgical BF16 component ablation (`lm_head`, `dl1_3b` experts, all MoE, dense) on a balanced subset to find
   what limits Top-1.
2. Weight-level changes: pure 3-tier without `dl1_3b`, full `T8` `lm_head`, or discrete Direct-L1 code refinement.
3. Calibration rebalance for `tool` sequences (KL `0.188`, Top-1 `84.93%`).
