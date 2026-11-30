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

## `/stats` shape (`schema` 1)

```text
schema        1
now_unix_ms   server clock
uptime_s      seconds since start
state         loading | ready | stopping
model         served id
fingerprint   hivengine-<version>-<git>
config        pack, ctx_size, slots, kv_dtype, act_dtype, drafter_dtype, drafter, prefill_chunk,
              prefix_disk, mem_budget_bytes      (from the command line; null = left to the pack)
counters      every /metrics value under its snapshot name, plus kv_capacity and free_slots
memory        footprint_bytes, peak_footprint_bytes, host_available_bytes   (null if unreadable)
history       interval_ms 1000, columns, samples: the last 900 (15 min), oldest first, each
              [t_unix_ms, generation_tokens_live, prefill_tokens_computed, running, waiting,
               kv_tokens_held, footprint_bytes]
recent        the last 64 finished or failed requests, newest first:
              t_unix_ms, id, route, stream, effort, slot, prompt_n, cached_n, gen_n, reasoning_n,
              forced_n, draft_n, draft_accepted_n, wait_ms, prefill_ms, decode_ms, finish, error
              (a failed row has error = code and null numbers)
```

The two token columns of `history` are counters that move *while* requests run
(`generation_tokens_live`, and `prefill_tokens_computed = prefill_tokens_total + prefill_tokens_live`),
so the rate between two samples is the work done in that second. The plain `_total` counters move
only when a request ends.

The page's "now" rates are the change between the last two samples, all slots together. Example:
`generation_tokens_live` 10 400 then 10 452 one second later → 52 decode tok/s.

Requests cancelled by the client or refused before a slot (429, 503) are not in `recent`; they are
counted in `counters`.

History is pushed by a task on the HTTP runtime once a second: one metrics snapshot and one ring
push under a short lock. It never waits on the engine thread.

`kv_dtype` and `act_dtype` show the `--kv-dtype` / `--act-dtype` flags; when a flag is left out the
pack's default applies and the field is null (the page says "pack default"; the start-up log line
`precision: kv=… act=…` names the resolved value).

## Preview without a model

The `dashboard_preview` example serves the scripted test core (`fixtures/packs/script`) behind the
real router on loopback, with a small built-in load so the numbers move. It needs the
`script-engine` feature, so it is never part of the release binary.

```bash
cargo run --profile test -p serve --features script-engine --example dashboard_preview
# then open http://127.0.0.1:18655/dashboard
# options: --port N  --slots N (1..8)  --no-load  --key-env VAR (require the key in $VAR)
```

`--profile test` (optimised, and shared with `./check.sh`'s build) keeps the scripted sampler quick;
the plain debug build works too but decodes only a few tokens a second. Its token rates come from
the script's delays and the host sampler, not from any model.
