# Benchmarking Ferro (`ferro-bench-v1`)

`tools/ferro_bench.py` is the standardized, stdlib-only (Python 3.9+) benchmark suite for Ferro (`hivengine --serve`) and external OpenAI-compatible servers (MLX Serve, llama.cpp, vLLM). It prioritizes real-life user latency (`ttft_ms`, `time_to_content_ms`, `itl_p50_ms`, `itl_p95_ms`, worst-slot `per_slot_min_tps`), honest cache-tier accounting, and zero-text privacy over vanity tok/s numbers.

## Profiles

| Profile | Use | Decode (0K) | Prefill depths *(auto-capped)* | Cached tails | Concurrency *(auto-capped)* | Vision |
|---|---|---|---|---|---|---|
| `quick` | Fast commit smoke | `2` runs · `low` (`256` tok) · `code` | `2K, 8K` (`+32K` if `ctx` fits) | `short` RAM | `C=2` | off |
| `standard` *(default)* | Daily / A/B baseline | `3` runs · `low` (`512`) + `high` (`1024`) · `code, math, prose` | `2K, 8K, 32K, 64K, 128K` | `short` (`64`) + `turn` (`1K`), RAM + Disk* | `C=2, 4, 8` | auto |
| `deep` | Release / hardware gate | `5` runs · `low` (`512`) + `high` (`1024`) · `code, math, prose` | `2K, 8K, 32K, 64K, 128K, 196K, 256K` | `short` (`64`) + `turn` (`1K`), RAM + Disk* | `C=2, 4, 8` + `C=4 plain` | auto |

*\*Disk tier runs automatically when `GET /stats` reports `config.prefix_disk == true` (skip with `--no-disk-test`; force with `--force-disk-test`). Depths are filtered to `D + deep_gen_tokens + 256 <= ctx_size` and concurrency to `C <= slots`. Vision auto-skips on HTTP 400.*

## Common Commands

### Qwen4-35B-A3B (Ferro auto-detects `model`, `config`, `drafter`, and `/stats`)
```bash
python3 -I tools/ferro_bench.py run \
  --base-url http://127.0.0.1:18661/v1 \
  --key-env HIVE_API_KEY \
  --profile standard \
  --env-note "FERRO_PREFILL_INT8=1" \
  --jsonl ~/hive-exl3-data/runs/baselines/qwen4-s1-standard.jsonl
```

### Inkling 2 Mini (deep release gate up to 256K + vision)
```bash
python3 -I tools/ferro_bench.py run \
  --base-url http://127.0.0.1:18650/v1 \
  --key-env HIVE_API_KEY \
  --profile deep \
  --jsonl ~/hive-exl3-data/runs/baselines/inkling2-s1-deep.jsonl
```

### External OpenAI-Compatible Server (MLX Serve / llama.cpp / vLLM)
When `GET /stats` returns 404, `ferro_bench.py` falls back cleanly to `openai_compat` mode (omits Ferro-only `enable_drafter` and uses client timings). Pass `--model` and optional metadata tags:
```bash
python3 -I tools/ferro_bench.py run \
  --base-url http://127.0.0.1:8080/v1 \
  --model qwen4-mlx \
  --profile standard \
  --ctx-size 32768 --slots 4 --kv-dtype q8_0 --drafter off --efforts none \
  --jsonl ~/hive-exl3-data/runs/baselines/external-mlx.jsonl
```

### Two-Phase Cold-Restart Disk Prefix Cache Proof
When a server also holds a volatile RAM pool (e.g. Qwen4 `Qwen4RamPool`), single-session slot eviction hits `ram_pool` (`cache_tier=ram_pool`). To prove cold-process NVMe disk restore across a full restart:
```bash
# 1. Seed prefixes and write deterministic manifest (stores only depth/salt/n_blocks, zero prompt text)
python3 -I tools/ferro_bench.py run \
  --base-url http://127.0.0.1:18661/v1 --key-env HIVE_API_KEY \
  --depths 2K,8K,32K --cache-phase seed --cache-state ~/hive-exl3-data/runs/disk-state.json

# 2. Owner restarts the server cleanly (same prefix-cache disk directory)

# 3. Restore byte-identical prefixes and verify delta(prefix_disk_hits_total) > 0
python3 -I tools/ferro_bench.py run \
  --base-url http://127.0.0.1:18661/v1 --key-env HIVE_API_KEY \
  --cache-phase restore --cache-state ~/hive-exl3-data/runs/disk-state.json \
  --jsonl ~/hive-exl3-data/runs/baselines/qwen4-disk-restore.jsonl
```

### Comparing Runs (`compare`)
```bash
python3 -I tools/ferro_bench.py compare base.jsonl cand.jsonl --fail-on-regression
# Intentional cross-pack or cross-hardware comparison (S1 vs Q1, Studio vs MBP):
python3 -I tools/ferro_bench.py compare base.jsonl cand.jsonl --allow-mismatch
```
Default regression gates (`--fail-on-regression` exits `1`): `-3%` decode/prefill/batch tok/s, `+5%` cached TTFT, `+2%` peak RAM, any canary or greedy plain-vs-draft parity failure, or any `CONFIG MISMATCH` (`chip`, `model`, `kv_dtype`, `act_dtype`, `prefill_chunk`, `drafter`, `drafter_dtype`) without `--allow-mismatch`.

## What Each Workload Measures

- **Header & Quiet-Host Guard (`record=meta`):** Records host chip/OS/git SHA, `/stats` config + memory bill, and performs a read-only localhost `ps` scan flagging `warning=noisy_host` if any non-target process exceeds `2 GiB` RSS or `rustc`/`cargo`/`clang`/`mlx` is active.
- **Canary (`canary`):** Greedy `19 * 23 = 437` check (both plain and draft when drafter is active); stops early if the server does not answer.
- **Decode 0K (`decode/{mode}/{effort}/{domain}`):** 4 modes (`greedy_plain`, `greedy_draft`, `sample_plain`, `sample_draft`) × efforts (`low`/`high`) × 3 pinned prompts (`code`, `math`, `prose`). Sampled modes pin `T=1.0, top_p=0.95, top_k=20` with fixed seeds (`42, 43, ...`). Run 1 of each `(effort, domain)` runs paired greedy plain → 1-token flush → greedy draft on identical tokens and enforces SHA-256 bit-exact parity (`record=parity`). Single-stream Ferro calls diff `/stats` `spec_decode_num_drafts_total` for exact `tok_per_round` and `ms_per_round`.
- **Prefill Cold + Deep Sampled Decode (`prefill_cold/{D}`, `decode_deep/sample_draft/{D}`):** Non-repeating deterministic diverse corpus (`diverse_corpus`) calibrated to `[D, D + 2%]` with a fresh salt per run (`cached_n == 0`). Reports both `cold_ple_run1_tps` (run 1) and `warm_median_tps` (runs `2..N`), and generates `256` sampled draft tokens after each cold prefill.
- **Prefill Cached + Deep Greedy Decode (`prefill_cached/{tier}/{D}/{tail}`, `decode_deep/greedy_draft/{D}`):** Uses the anchor-checkpoint layout (`system` = shared prefix `>= D`, `user` = fresh `short` ~64 tok or `turn` ~1024 tok). Reports `ttft_ms`, `cache_hit_pct`, `uncached_tokens`, honest `tail_prefill_tps` (uncached tokens only, never `prompt_n / ttft_s`), and paired `ttft_speedup` vs cold TTFT. Verifies cache tier (`slot_ram` / `ram_pool` / `disk` / `miss`) directly from `/stats` deltas.
- **Multi-Slot Concurrency (`batch/c2`, `batch/c4`, `batch/c8`, `batch/c4_plain`):** Heterogeneous load (rotated domains, varied `512..4096` diverse context sizes, distinct fixed seeds) launched simultaneously via `threading.Barrier(C)`. Reports `agg_tps`, `per_slot_p50_tps`, `per_slot_min_tps` (worst straggler), `ttft_p50_ms`, `ttft_p95_ms`, `itl_p95_ms`, and diagnostic `sum_tps`.

## JSONL Schema (`ferro-bench-v1`) & Privacy

One JSON object per line; **zero** API keys (scrubbed to `«key»`), prompt text, model outputs, or base64 image bytes are ever written:

| `record` | Key fields |
|---|---|
| `meta` | `schema`, `timestamp_utc`, `profile`, `engine`, `endpoint`, `host`, `server.{model,fingerprint,config,memory_start}`, `warnings` |
| `run` | `test`, `run_idx`, `domain`/`mode`/`effort`/`depth`/`tail`/`cache_tier`, `client.{ttft_ms,time_to_content_ms,itl_p50_ms,itl_p95_ms,wall_s,client_decode_tps}`, `server.{prompt_tokens,cached_tokens,completion_tokens,reasoning_tokens,content_tokens,finish_reason,server_decode_tps,peak_ram_gib}`, `spec.{draft_accept_rate,draft_rounds,tok_per_round,ms_per_round}`, `sha256_prefix`, `error` |
| `parity` | `key`, `effort`, `domain`, `plain_sha256`, `draft_sha256`, `plain_ct`, `draft_ct`, `match` |
| `summary` | `test`, `key`, `n_ok`, `n_total`, `median`, `min`, `max` *(plus `p10`/`p90` in `deep`; `cold_ple_run1_tps`/`warm_median_tps` on cold prefill)* |
| `end` | `wall_s`, `peak_ram_gib`, `footprint_gib`, `failed_runs`, `canary_fails`, `parity_passed`, `parity_total`, `parity_fails`, `warnings`, `verdict` |
