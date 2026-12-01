# Live dashboard

`hivengine --serve` answers two routes for a live view of the engine:

| route | key | what |
|---|---|---|
| `GET /dashboard` | **not needed** | one constant HTML page (inline CSS and JS, nothing external) |
| `GET /stats` | needed, like every other route | one JSON page of live numbers; the page polls it every second |

Open `http://127.0.0.1:18650/dashboard` in a browser. If the server has a key (`--api-key-env`) the
page shows a key field; the key is kept in that tab's `sessionStorage` only (never `localStorage`,
never a URL) and sent as `Authorization: Bearer …`.

## Why `/dashboard` needs no key

A browser cannot add an `Authorization` header when it opens a page, so the page itself has to be
answered without one. It is safe because the page is a constant string compiled into the binary:
no model id, fingerprint, version or counter is in it. Every number it shows comes from `/stats`,
which needs the key. Only `GET` on the exact path `/dashboard` is exempt (`is_public_dashboard_shell`
in `crates/serve/src/http/mod.rs`); any other method or path goes through the key check first.

The page is sent with `Cache-Control: no-store`, `X-Content-Type-Options: nosniff`,
`Referrer-Policy: no-referrer`, `X-Frame-Options: DENY` and the policy
`default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'`.
It writes every server string with `textContent`, never as HTML.

## Privacy rule

`/stats` never holds prompt text, output text, image bytes or the key. A request row is numbers,
the request id, the route, the finish word, the effort label and the error code.

## What the page shows

Top bar: the served model id, the state (`Ready` with an amber dot; `Loading` and `Key needed`
grey; `Stopping` and `Disconnected` red), the run's chips (pack, KV dtype, activation dtype,
drafter, slots × context), uptime, the 1 / 5 / 15 min window switch and the theme button (Auto,
Light, Dark; the choice is kept in `localStorage`, the key never is).

| area | what it shows, in plain words |
|---|---|
| Decode speed | generated tokens per second, all slots together, averaged over the last 3 s; under it how many requests are decoding, the speed per decoding request, the peak in the window and the KV cache hit rate over the requests in `recent` |
| Prefill speed | two figures: prompt tokens **computed** per second now (the main figure, filled slate area), and prompt tokens made ready **with cache** per second (computed + reused from the KV cache; grey line, same scale); under them how many requests are prefilling and the computed peak in the window. An older server without the `prefill_tokens_cached` column shows `—` for the with-cache figure |
| Time to first token | median of queue wait + prefill over the last 24 finished requests; each dot is one request on a 0.05–20 s log scale, the amber bar the median |
| Slots dial | requests holding a slot / slots; red when requests wait |
| KV cache fill dial | KV tokens held / KV capacity (slots × context) |
| Memory dial | process footprint now; arc = footprint / `--max-resident-mem` budget, the small tick the peak; red above 92 % of the budget |
| Drafter dial | accepted / drafted tokens since start; `off` when no drafter is loaded |
| Memory bill | the boot-time bill as a bar against the budget: weights, KV cache, scratch (and other, if any); legend adds headroom (budget − footprint now) and "Mac free" (memory the host could still give). Without a bill (scripted core, other packs) one "In use" segment against the budget, or no bar if there is no budget either |
| Since start | finished requests (with cancelled and failed), prompt tokens with the share served from the KV cache (`cache` below), tokens generated |
| Recent requests | the 12 newest rows: time, route, slot, a bar of where the time went (wait grey, prefill blue, decode amber, scaled to the longest row shown), prompt tokens, cache hit, generated tokens, first-token time, decode tok/s, finish word |

Every figure has a fallback: a missing or zero denominator shows `—` or plain words ("no budget
set", "no finished requests yet", "pack default"), never NaN. Before the first answer the page
draws its empty layout; a 401 shows the key field; a network error keeps the last data dimmed,
shows `Disconnected` and retries every 5 s.

**KV cache hit rate.** Token-weighted: cached prompt tokens ÷ prompt tokens, summed over the
requests in question, so a long prompt counts more than a short one. Example: two requests with
prompts of 10 000 and 1 000 tokens, of which 8 000 and 0 came from the cache → 8 000 ÷ 11 000 =
73 % (not the 40 % a per-request average of 80 % and 0 % would give). The hero figure uses the
finished rows in `recent` (up to 64); "since start" uses `cache.cached_tokens ÷ cache.prompt_tokens`.

## `/stats` shape (`schema` 1)

```text
schema        1
now_unix_ms   server clock
uptime_s      seconds since start
state         loading | ready | stopping
model         served id
fingerprint   hivengine-<version>-<git>
config        pack, ctx_size, slots, kv_dtype, act_dtype, drafter_dtype, drafter, prefill_chunk,
              prefix_disk, mem_budget_bytes      (see "dtypes" below)
counters      every /metrics value under its snapshot name, plus kv_capacity, free_slots and
              prefill_tokens_cached_total (not on /metrics; see below)
memory        footprint_bytes, peak_footprint_bytes, host_available_bytes   (null if unreadable)
              bill: { weights_bytes, kv_bytes, scratch_bytes, safety_bytes, other_bytes,
                      total_bytes } | null                              (added; see below)
cache         prompt_tokens, cached_tokens: lifetime sums of prompt_n and cached_n over
              finished requests                                        (added)
history       interval_ms 1000, columns, samples: the last 900 (15 min), oldest first, each
              [t_unix_ms, generation_tokens_live, prefill_tokens_computed, running, waiting,
               kv_tokens_held, footprint_bytes, prefill_tokens_cached]
              (columns are only ever appended, so no index moves; read new ones by name)
recent        the last 64 finished or failed requests, newest first:
              t_unix_ms, id, route, stream, effort, slot, prompt_n, cached_n, gen_n, reasoning_n,
              forced_n, draft_n, draft_accepted_n, wait_ms, prefill_ms, decode_ms, finish, error
              (a failed row has error = code and null numbers)
```

The three token columns of `history` are counters that move *while* requests run
(`generation_tokens_live`, `prefill_tokens_computed = prefill_tokens_total + prefill_tokens_live`,
and `prefill_tokens_cached`), so the rate between two samples is the work done in that second.
The plain `_total` counters move only when a request ends.

The page's "now" rates are the change between the last two samples, all slots together. Example:
`generation_tokens_live` 10 400 then 10 452 one second later → 52 decode tok/s.

### Prefill speed with cache

`prefill_tokens_cached` (also `counters.prefill_tokens_cached_total`) counts prompt tokens reused
from the KV cache. It only grows and is not on `/metrics`. The page shows

```text
with cache tok/s = computed tok/s + cached tok/s   (same samples, same last-3 s average)
```

Example: a 10 000-token prompt with 7 500 tokens reused and 2 500 computed in 1 s → computed
2 500 tok/s, with cache (2 500 + 7 500) / 1 = 10 000 tok/s.

The reused tokens are credited pro rata while the prefill runs, so the figure is smooth rather than
one spike at admission: after each chunk, with `done` of the `todo = prompt − cached` tokens
computed, the counter has received `floor(cached × done / todo)` for that request (in the example,
3 cached tokens per computed token), and exactly `cached` after the last chunk. A prompt that is
fully cached (nothing to compute) is credited all at once when it is admitted; a request cancelled
or failed mid-prefill keeps what it was credited and gets nothing more.

Requests cancelled by the client or refused before a slot (429, 503) are not in `recent`; they are
counted in `counters`.

History is pushed by a task on the HTTP runtime once a second: one metrics snapshot and one ring
push under a short lock. It never waits on the engine thread.

### dtypes

Before the model is ready, `kv_dtype` and `act_dtype` show the `--kv-dtype` / `--act-dtype` flags
(null when left to the pack; the page says "pack default"), `drafter_dtype` the drafter flag or its
default, and `drafter` is false only with `--no-drafter`. Once an Inkling 2 pack is ready they show
what the load resolved: the real KV and activation dtypes, `drafter` true only when a drafter is
actually loaded, and `drafter_dtype` null when none is. The scripted core reports nothing, so its
fields stay as the flags give them.

### `memory.bill`

The memory bill computed at boot (`model_inkling2::bill`), grouped by term name:

| group | bill terms |
|---|---|
| `weights_bytes` | `weights.text`, `weights.vision`, `drafter.weights` |
| `kv_bytes` | `kv.full`, `kv.rings`, `kv.tails`, `drafter.rings`, `checkpoints`, `shared_prefix` |
| `scratch_bytes` | `scratch.text`, `scratch.vision` |
| `safety_bytes` | `safety` |
| `other_bytes` | any term not named above (0 today) |

`total_bytes` is the sum of the five and equals the bill's own total. The bill is a plan made
before the load, so the footprint the process actually reaches can differ. `bill` is null before
ready, for the scripted core and for any pack kind without a bill.

### `cache`

Two counters kept in the HTTP layer next to the `recent` ring and fed by the same finished
requests (failed ones add nothing). They are not on `/metrics`. Unlike the ring they never forget,
so "since start" stays right after more than 64 requests.

## Preview without a model

The `dashboard_preview` example serves the scripted test core (`fixtures/packs/script`) behind the
real router on loopback, with a small built-in load so the numbers move. It needs the
`script-engine` feature, so it is never part of the release binary.

```bash
cargo run --profile test -p serve --features script-engine --example dashboard_preview
# then open http://127.0.0.1:18655/dashboard
# options: --port N  --slots N (1..8)  --no-load  --no-info  --key-env VAR (require the key in $VAR)
```

`--profile test` (optimised, and shared with `./check.sh`'s build) keeps the scripted sampler quick;
the plain debug build works too but decodes only a few tokens a second. Its token rates come from
the script's delays and the host sampler, not from any model.

The preview reports a fixed **fake** memory bill (weights 15 GiB, KV 19 GiB, scratch 3 GiB, safety
1 GiB), a fake 48 GiB budget and fake dtypes (q8 / f16 / i8 drafter), and says so in the pack name;
the footprint is the preview process's own (a few MiB). `--no-info` leaves all of that out, which
shows the page's fallbacks. Cache reuse is **fake** as well: the preview turns on the script core's
`fake_prefix_reuse` (off by default, so tests are unchanged), which reports as reused the common
prefix of each prompt with the prompt that slot last began with. Nothing is really kept; it only
makes the hit rate and the with-cache prefill figure move. The scripted core drafts nothing, so the
Drafter dial shows `—`.
