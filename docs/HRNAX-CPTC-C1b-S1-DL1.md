# HRNAX CPTC C1b & `S1-DL1` (`qwen4-35b-a3b-dl1-s1`) Verification Receipt

**Date:** 2026-12-06  
**Worktree / Branch:** `hive-exl3-cptc-c0` (`cptc-c0`)  
**Staged Binary:** `/Users/inference/hive-exl3-data/builds/hivengine-cptc-dl1-ferro`  
**Pack:** `/Users/inference/hive-exl3-data/packs/qwen4-35b-a3b-dl1-s1` (`hrnax-v6`, pure 3-tier `[n8, n6, n4]` with `t4_codec = dl1_4b`)

---

## 1. Gate C1b Track 1: Real `Qwen4-35B-A3B` RTN Sweep (`sealed_256`)

Measured on Colab G4 (`sm_120`) across all 131,072 blind `sealed_256` tokens (`2026-12-06-cptc-c1b-rtn-sweep.json`):

| Arm | Budget / Config | `KL` | `med KL` | `p95 KL` | `top1` | `PPL` | Elapsed (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `moe_all_t4_heq` | All-MoE T4 | 0.223790 | 0.021908 | 1.066287 | 84.61% | 20.519 | 91.5 |
| `moe_all_t5_heq` | All-MoE T5 | 0.158940 | 0.011373 | 0.746467 | 87.17% | 21.608 | 92.0 |
| `moe_all_dl1_4b_heq` | All-MoE `dl1_4b` (-16.0% KL vs T4) | 0.188007 | 0.016193 | 0.902789 | 86.01% | 20.847 | 328.6 |
| `moe_all_dl1_3b_heq` | All-MoE `dl1_3b` | 0.293310 | 0.035041 | 1.421234 | 82.17% | 19.566 | 565.7 |
| `moe_all_dl1_3b_fast_heq` | All-MoE `dl1_3b_fast` | 0.306116 | 0.040797 | 1.489607 | 81.85% | 19.191 | 202.9 |
| `moe_all_dl1_2b_v4_heq` | All-MoE `dl1_2b_v4` | 0.540575 | 0.118798 | 2.582275 | 75.08% | 16.780 | 196.1 |
| `s1_mckp_hrnax_t4_t6_t8` | `16.7 GiB`, `4.4533 bpw` (baseline S1) | 0.187880 | 0.014736 | 0.888267 | 86.38% | 21.299 | 90.9 |
| `s1_mckp_dl1_4b_t6_t8` | `16.7 GiB`, `4.4533 bpw` (`dl1_4b` -13.4% vs S1) | 0.162752 | 0.011504 | 0.763444 | 87.26% | 21.359 | 279.1 |
| `s1_mckp_dl1_3b_4b_t6_t8` | `16.7 GiB`, `4.4533 bpw` (+0.0308 gain, Gate C1b-3 PASS) | 0.157079 | 0.010750 | 0.732824 | 87.48% | 21.238 | 306.7 |

---

## 2. Full 40-Layer `S1-DL1` PTQ Cooks (`sealed_256`)

Cooked on `s1-32g` (`avg_bpw = 4.4533`, `total_moe_gib = 16.700 GiB`, `pack = 19.565 GiB`, `6` shards, `1730` tensors, `dl1_lookahead = 6`, `dl1_passes = 2`):

| Cook Variant | Colab GPU | Status / Compatibility | `KL` | `med KL` | `p95 KL` | `top1` | `PPL` | Elapsed (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `S1-32G` Baseline (PTQ) | — | Historical S1 PTQ baseline | 0.1688 | — | — | — | — | — |
| `S1-32G` Final (with SU/re-cook) | — | Production baseline | 0.1585 | — | — | — | — | — |
| `S1-DL1` + T5 (4-tier `[n8,n6,n5,n4]`) | G4 (`sm_120`) | Bonus research receipt only (`admit` rejects 4-tier in Ferro) | 0.143914 | 0.010245 | 0.649359 | 87.98% | 21.591 | 6807.6 |
| **`S1-DL1 --no-t5` (3-tier `[n8,n6,n4]`)** | A100 (`sm_80`) | **Shipped Ferro pack (`ADMITTED`, `13/13` SHA-256 OK)** | **0.142098** | **0.010286** | **0.643126** | **87.98%** | **21.741** | **6186.0** |

Pure 3-tier `--no-t5` `S1-DL1` reduces blind `sealed_256` KL by **15.8%** relative to `S1-32G` PTQ (`0.142098` vs `0.1688`) and **10.3%** relative to `S1-32G` Final (`0.1585`), while using the exact same `4.4533 bpw` / `16.700 GiB` MoE budget and fitting Ferro's native 3-tier Metal kernels cleanly.

---

## 3. Ferro Admission, Preflight & Live Apple M5 Max Verification

### Admission & Preflight (`hivengine-cptc-dl1-ferro`)

- `admit`: **`ADMITTED`** — `arch = qwen4_moe`, `dialect = official_hf`, `experts = hrnax_split_t8_t6_dl1_4b`, `weights = hrnax-v6 (t4_codec=dl1_4b)`, `1730` core tensors (`19.56 GiB`), external BF16 PLE (`38.15 GiB` disk / `mmap`).
- `preflight --no-drafter`: **`PREFLIGHT OK`** — bill `21.163 GiB` (`19.565` weights + `0.337` Q8 KV + `1.200` scratch).
- `preflight` + `qwen4-35b-a3b-dflash2`: **`PREFLIGHT OK`** — `dflash2` `5` layers (`0.49 GiB INT8`, `id f952c824`), bill `21.822 GiB`.

### Live `--serve` Results (128 GiB M5 Max, `kv=q8`, `ple=mmap`, `ctx=32768`, greedy `T=0, seed=42`)

Measured runs on `127.0.0.1:18421` (`dflash2` symlinked inside the pack at `dflash2/ -> ../qwen4-35b-a3b-dflash2`):

| Mode | Footprint | `Canary` (`19×23`) | `Python 256` (`55 -> 256`) | `Reasoning low` (`65 -> 169`) | `Long 3.25K cold` | `Long 3.25K warm` (`cached=2048`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Raw (`--no-drafter`)** | `20.35 GiB` | `79.7 tok/s` (`437`) | `90.2 tok/s` | `88.9 tok/s` (`$0.05`) | `88.0 tok/s` (`prefill 1.8s`) | `89.9 tok/s` (`prefill 0.4s`) |
| **+ DFlash2** | `20.99 GiB` | `117.6 tok/s` (`tau=4.00`) | `191.6 tok/s` (`204/352`, `tau=5.00`) | `217.0 tok/s` (`136/238`, `tau=5.00`) | `108.2 tok/s` (`78/331`) | `110.7 tok/s` (`78/331`) |
| *Ref: `S1-32G` Raw* | *`20.25 GiB`* | *`90.6 tok/s`* | *`91.1 tok/s`* | *`89.4 tok/s`* | *`88.8 tok/s`* (`1.88K`) | *`93.2 tok/s`* (`1.88K`) |
| *Ref: `S1-32G` + DFlash2* | *`20.89 GiB`* | *`126.1 tok/s`* | *`248.4 tok/s`* | *`257.1 tok/s`* | *`170.0 tok/s`* (`1.88K`) | *`179.7 tok/s`* (`1.88K`) |

- **Bit-identical parity (`Raw` vs `+ DFlash2`):** **5/5 SHA-256 exact match**:
  - `Canary`: `0ef962215cc0`
  - `Python 256`: `fe0fc1b2fbc2`
  - `Reasoning low`: `792816cca5ae`
  - `Long 3.25K cold`: `028e2097afbf`
  - `Long 3.25K warm`: `028e2097afbf`
