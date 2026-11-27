# HR-NAX Gate N0 — native experts and exact attention on M5 Max

2026-11-27, Plan N §4 (`plans/PLAN-hrnax-N-G0.md` in the Hivengine workspace). Branch `hrnax-n0`. Synthetic
weights only; no model loaded. Raw log: `~/hive-exl3-data/runs/2026-11-27-hrnax-n0-gate.txt` (six runs: 1–3 the
gate, 4–5 prefill work, 6 the no-load ceiling).

## Answer first: prefill

**NVFP4 expert prefill reaches 85% of today's T4: MISSED.** Best 47.58 TF `gate_up` / 46.26 TF `down` vs
same-run T4 NAX 55.93 / 54.14 TF (−14.9% / −14.6%). MXFP8 reaches 42.83 / 41.62 TF (−23.4% / −23.1%).
Expert GEMM time at M=2048 (one MoE visit, 16,384 slots): T4 3.110 + 1.607 = 4.72 ms; NVFP4
174.0 GFLOP ÷ 47.58 TF + 87.0 GFLOP ÷ 46.26 TF = 3.66 + 1.88 = **5.54 ms (+0.82 ms, +17%)**.
NVFP4 does beat the H0b T4 figures quoted in the brief for `gate_up` (37.5 TF) but not for `down` (47.7 TF).

What limits it: T4 feeds `matmul2d` straight from device memory in a hardware 4-bit format. NVFP4 cannot (a scale
every 16 k), so each K chunk is decoded by the threadgroup into half/bfloat and fed from threadgroup memory. Even
*plain* half/bfloat weights through the same path reach only 37.4–37.9 TF (direct from device: 34.1–37.3 TF) — so
the 4.5-bit decode is not the loss (NVFP4 beats plain half by 26%); the loss is the 16-bit operand path vs the
hardware int4 path.

## Guard (quiet window)

```
guard: Apple M5 Max (applegpu_g17s), macOS 27.2.1, commit c5f9bac2374c, available 94.3 of 128.0 GiB, AC power yes, compilers none, >2 GiB none -> QUIET
end guard: ... commit c5f9bac2374c, available 88.6 of 128.0 GiB, AC power yes, compilers none, >2 GiB none -> QUIET
```
Process list via libproc (the sandbox blocks `ps`): ~572 processes readable, 300 system/other-user processes not
readable; readable processes summed to 37 GiB, matching memory in use. Runs 1–3 (commits `c5eef4e`, `40280c0`,
`c5f9bac`) were all QUIET; run 3 is the official table below (runs 2–3 only added prefill tile shapes).

## Verdicts (run 3; a miss is MISSED, never relaxed)

| case | measured | bar | verdict |
|---|---|---|---|
| NVFP4 decode M=1 D=8 (gate_up+down) | 519.0 GB/s (same-run T4 521.7; 99.5%) | ≥ 535 GB/s | **MISSED** |
| NVFP4 verify M=8 D=32 | 534.0 GB/s (T4 535.4; 99.8%) | ≥ 535 GB/s | **MISSED** |
| NVFP4 verify M=8 D=48 | 538.1 GB/s (T4 546.3; 98.5%) | ≥ 535 GB/s | PASS |
| NVFP4 verify M=8 D=64 | 536.3 GB/s (T4 538.2; 99.6%) | ≥ 535 GB/s | PASS |
| MXFP8 decode M=1 D=8 | 534.9 GB/s (100.2% of T8 533.7) | ≥ 95% of same-run T8 | PASS |
| MXFP8 verify M=8 D=32 | 547.8 GB/s (99.5% of T8 550.6) | ≥ 95% of T8 | PASS |
| MXFP8 verify M=8 D=48 | 551.9 GB/s (100.4% of T8 549.9) | ≥ 95% of T8 | PASS |
| MXFP8 verify M=8 D=64 | 548.1 GB/s (98.6% of T8 556.0) | ≥ 95% of T8 | PASS |
| NVFP4 prefill gate_up M=2048 Zipf | 47.58 TF (half tile, 64×32×64, 4 SG) | ≥ same-run T4 55.93 TF | **MISSED** |
| NVFP4 prefill down | 46.26 TF (half, 64×32×64) | ≥ T4 54.14 TF | **MISSED** |
| MXFP8 prefill gate_up | 42.83 TF (half, 64×32×64) | ≥ T4 55.93 TF | **MISSED** |
| MXFP8 prefill down | 41.62 TF (bfloat, 64×32×64) | ≥ T4 54.14 TF | **MISSED** |
| BF16 attn decode, visit set M=1 (x half / bfloat) | 451.7 / 455.5 GB/s | ≥ 500 GB/s | **MISSED** |
| BF16 attn decode, visit set M=8 (x half / bfloat) | 418.0 / 412.9 GB/s | ≥ 500 GB/s | **MISSED** |
| BF16 attn decode per shape (all 16 cases) | 154–493 GB/s (table below) | ≥ 500 GB/s | **MISSED** (all) |
| BF16 attn prefill q/gate 2304→3072 | 60.86 TF | ≥ 55 TF | PASS |
| BF16 attn prefill k/v 2304→1024 | 59.94 TF | ≥ 55 TF | PASS |
| BF16 attn prefill r 2304→384 | 58.07 TF | ≥ 55 TF | PASS |
| BF16 attn prefill o 3072→2304 | 61.81 TF | ≥ 55 TF | PASS |
| BF12 (stretch) | f64 decoder only; no kernels | ≥ 480 GB/s, ≥ 50 TF | NOT RUN |
| weights bit-exact vs f64 oracle | every E2M1 code × all 254 finite E4M3 scales; all 254 finite E4M3 codes × E8M0 10…246 | exact | PASS (tests) |
| outputs vs oracle, FP32 sums | decode ≤ 1.04e-7, prefill ≤ 4.3e-7, BF16 ≤ 1e-6 | rel ≤ 1e-6 | PASS (tests) |
| 0-ULP M=1 == M=8, decode == bucket (CAP 8 == CAP 16) | byte-identical (tests + in-run spot check) | 0 ULP | PASS |

**Run-to-run spread (decode GB/s, runs 1 / 2 / 3).** NVFP4 M=1: 516.6 / 521.0 / 519.0 (T4 538.3 / 518.0 / 521.7).
NVFP4 M=8 D=32: 521.9 / 536.5 / 534.0 (passed only in run 2). D=48: 535.4 / 540.6 / 538.1. D=64: 547.2 / 539.8 /
536.3. Today's T4 itself measures 518–550 GB/s, below H0b's 563–578; the brief asks to re-check against today's
baseline: **NVFP4 is at 96–101% of same-run T4 in every case and run**, so against "95% of today's T4" it would pass
everywhere. The stated 535 GB/s bar is kept as the verdict above.

## Same-run baselines (run 3)

| baseline | figure |
|---|---|
| T4 MoE bucket, gate_up+down | M=1 D=8 521.7 GB/s · M=8 D=32 535.4 · D=48 546.3 · D=64 538.2 |
| T8 MoE bucket, gate_up+down | M=1 D=8 533.7 GB/s · M=8 D=32 550.6 · D=48 549.9 · D=64 556.0 |
| T8 dense row, attention visit set | M=1 62.6 µs (429.1 GB/s) · M=8 84.8 µs (316.8 GB/s) |
| T4 / T8 MoE NAX prefill M=2048 Zipf | gate_up 55.93 / 49.89 TF · down 54.14 / 47.65 TF |
| T8 / T4 dense NAX prefill M=2048 | q 58.55 / 60.21 · k/v 56.52 / 57.44 · r 49.98 / 49.91 · o 57.84 / 58.91 TF |

## Detail (run 3)

Expert decode (bytes = codes + block scales actually read; NVFP4 4,478,976 B/expert, MXFP8 8,211,456, T4
3,990,528, T8 7,971,840; Gw/s = logical weights M·8·3·2304·1152 / t):

| case | NVFP4 | NVFP4 half-inner | MXFP8 | T4 | T8 |
|---|---|---|---|---|---|
| M=1 D=8 µs (GB/s) | 69.0 (519.0) | 68.3 (524.4) | 122.8 (534.9) | 61.2 (521.7) | 119.5 (533.7) |
| M=8 D=32 | 268.4 (534.0) | 272.9 (525.2) | 479.7 (547.8) | 238.5 (535.4) | 463.3 (550.6) |
| M=8 D=48 | 399.6 (538.1) | 399.8 (537.7) | 714.2 (551.9) | 350.6 (546.3) | 695.9 (549.9) |
| M=8 D=64 | 534.5 (536.3) | 524.8 (546.2) | 958.7 (548.1) | 474.5 (538.2) | 917.6 (556.0) |

NVFP4 with the brief's CAP=16 buckets: D=32 523.4, D=48 542.7, D=64 546.2 GB/s (production CAP=8 used in the bars,
as the T4 path does at M=8). M=1 `gate_up` alone is the weak spot: 477.9 GB/s (ALU: decode + FP32 FMA per weight
with one row); the half-inner-sum variant reaches 491.7 but has rel error 4.3e-4 (fails the 1e-6 FP32 bar), and
the total is unchanged (524 vs 519), so it is not worth it.

Dense BF16 decode (GB/s, x half / x bfloat / same-run T8 row):

| shape | M=1 | M=8 |
|---|---|---|
| q/gate 2304→3072 | 489.9 / 493.0 / 483.0 | 459.9 / 447.8 / 389.8 |
| k/v 2304→1024 | 424.2 / 427.2 / 349.5 | 361.0 / 359.1 / 229.6 |
| r 2304→384 | 185.5 / 186.9 / 176.2 | 154.5 / 160.3 / 103.9 |
| o 3072→2304 | 483.9 / 490.8 / 481.0 | 483.8 / 480.6 / 365.8 |
| visit set (26.84 M weights) | 118.8 µs / 117.8 µs / T8 62.6 µs | 128.4 µs / 130.0 µs / T8 84.8 µs |

BF16 moves bytes at the same or better efficiency than the T8 row kernel; the small `k/v` and `r` matrices are
latency-bound for both. Cost of exact BF16 attention on layers 0–17 at M=1: 42 visits × (118.8 − 62.6) µs =
**+2.36 ms/token** (Plan N §2.2 estimated +2.05 ms at 550 GB/s). In tok/s (Plan N §2.2 model, Q1 measured
16.01 ms = 62.5 tok/s): N0 experts at the measured rates read in 44 × 35.8 MB ÷ 519 GB/s + 4 × 65.7 MB ÷ 535 GB/s
= 3.53 ms vs Q1's 3.87 ms, so N0 ≈ 15.67 ms = **63.8 tok/s**; N1-BF16 = 15.67 + 2.36 = 18.03 ms = **55.5 tok/s**
(−11% vs Q1). Drafter on (M=8 verify): +42 × 43.6 µs = +1.83 ms per round against ~−1.80 ms from native experts,
so ≈ Q1's 152 tok/s.

Prefill tiles tried (TF, NVFP4 gate_up half / MXFP8 gate_up half; TM×TN×TK, simdgroups): 64×64×64 S4 42.47 / 39.85 ·
64×64×128 S4 33.86 / 33.12 · 32×64×64 S2 32.35 / 30.43 · 64×128×64 S4 30.11 / 28.28 · 64×32×128 S4 44.45 / 41.33 ·
64×32×256 S4 29.72 / 28.84 · **64×32×64 S4 47.58 / 42.83** · 64×32×128 S2 38.62 / 37.45 · 64×16×256 S4 33.01 / 31.09 ·
64×32×32 S4 43.17 / 39.30 · 64×16×64 S4 37.25 / 34.00 · 64×16×128 S4 37.46 / 34.48 · 64×32×64 S2 44.49 / 41.75.
Half vs bfloat tiles differ by ≤ 1.3 TF. Decode placement: whole threadgroup decodes the next K chunk into a
double buffer while `matmul2d` runs on the current one (one barrier per chunk). Ceilings (plain weights, same
path): staged 37.4–37.9 TF, direct-from-device 34.1–37.3 TF.

## Prefill work after the gate (owner: "more prefill work"; runs 4–5, same quiet window)

Both runs QUIET (guard at start and end; timed at commits `fd14b99`, `857bbfa`, rebased onto `hrnax-n` as
`5347727`, `85a3d51` with identical trees). Same-run T4 NAX 56.27 / 54.77 and
56.16 / 55.05 TF.

| idea | why | NVFP4 gate_up / down (TF, half tile) | effect |
|---|---|---|---|
| best gate tile 64×32×64, 4 SG, double buffer | — | 48.08 / 47.23 (run 4), 48.07 / 47.22 (run 5) | reference |
| TM=128 tiles (64×32 and 64×64 per SG pair) | Zipf p50 82 rows/expert: decode each weight once instead of twice | 45.13 / 44.74 | worse |
| single-buffered tile (half the threadgroup memory) | occupancy | 45.88 / 45.07 (64×32), 46.01 / 45.30 (64×64) | worse (64×64 single beats 64×64 double, 42.9) |
| 16-weight decode items | with 64×32×64 only 64 of 128 threads decoded | 46.26 / 44.94 | worse |
| NVFP4 "tiny" tile: `code × scale × 2^-14` in half (subnormals), 2^14 folded into g | one multiply per pair fewer | 46.61 / 45.48 (exact: oracle rel 3.5e-7, so matmul2d keeps half subnormals) | no gain |

MXFP8 best stays 43.8 / 42.7 TF. Cutting decode work (TM=128 halves it per FLOP; tiny tiles cut ALU) does not
move the figure.

**No-load ceiling (run 6, 13:35–13:37, QUIET, commit `c0e415c`).** Same 64×32×64 loop, weights never written to
the tile: 54.01 / 53.43 TF (half), 54.33 / 53.31 TF (bfloat), vs same-run T4 56.23 / 55.17 and NVFP4 48.31 / 47.26.
So the threadgroup-operand `matmul2d` loop alone costs ~4% vs T4 (54.0 ÷ 56.2 = 0.96), and staging the NVFP4 tile
costs another ~11% (48.3 ÷ 54.0 = 0.89). Since halving the decode arithmetic changed nothing, that 11% is latency:
each chunk's device loads must land before the barrier.

**Owner ruling 2026-11-27 ~13:40: prefill accepted as is** (≈ +0.8 ms per 2048-token MoE pass, ≈ −4% long-prompt
prefill).

## Future optimization (prefill)

- **What limits it.** T4 feeds `matmul2d` from device memory in a hardware 4-bit format; NVFP4 cannot (an E4M3 scale
  every 16 k), so each K chunk is decoded into a threadgroup tile. Ceiling of that loop with no loads: ~54 TF
  (−4% vs T4). Measured NVFP4: ~48 TF (−14%). The gap to the ceiling is load latency at each chunk barrier, not ALU.
- **Tried (runs 1–5):** 26 tile configurations (TM 16–128, TN 16–128, TK 32–256, 1–8 simdgroups), half vs bfloat tiles
  (≤ 1.3 TF apart), double vs single buffer, 32- vs 16-weight decode items, exact "tiny" NVFP4 tiles (one multiply
  per pair; `matmul2d` keeps half subnormals exactly). Best: 64×32×64, 4 simdgroups, double buffer, half tile.
- **Candidate next designs** (in order of expected value):
  1. Software pipelining in registers: load the raw codes and scales of chunk c+2 into registers before
     `matmul2d` on chunk c, decode and store them after, so device latency hides behind the matrix work. Bound:
     the 54 TF ceiling.
  2. Copy raw NVFP4 bytes (4.5 bits/weight) into threadgroup memory asynchronously a chunk ahead, then decode
     from threadgroup memory; same aim with less register pressure, if the Metal 4 toolchain exposes an
     asynchronous copy.
  3. Fewer, longer `matmul2d` calls: stage two K chunks per barrier with split roles (half the simdgroups decode
     while the other half multiply), trading tile size against barrier count.
  4. If a future OS exposes a hardware FP4/FP8 operand with block scales for `matmul2d`, use it directly (H0
     measured 62 TF for unscaled FP4).
  None can beat ~54 TF without removing the threadgroup operand, so the best case is about −4% vs T4.

## What was built

- `hrnax-ref::native`: bit-field `f64` decoders for E2M1, E4M3 (OCP `e4m3fn`), E8M0, BF16, BF12 (Plan N §9.2;
  decoder + edge tests only), NVFP4 / MXFP8 matrix decoders, MXFP8 half-fold check.
- `hrnax-kernels::n0` + `msl/n0_*.metal` (from scratch): NVFP4 / MXFP8 decode M=1 gathered and bucketed verify
  (E2M1 → half by bit placement, ×2^14 and ×2^8 folded into g; FP32 products and sums); sorted prefill via
  threadgroup decode to exact half/bfloat + one `matmul2d` per K chunk into one FP32 accumulator (no rescale);
  dense BF16 decode row (x half or bfloat) and `matmul2d(bfloat, bfloat)` prefill; weight probe; pub wrappers
  over the production T4/T8 projection kernels for same-run baselines.
- Tests (`tests/n0_formats.rs`, in `./check.sh`), bench (`tests/bench_n0.rs`, `#[ignore]`, quiet guard, smoke mode).

Limits found: MXFP8 decode needs E8M0 e ≤ 246 (e ≥ 10 keeps FP32 products normal); the MXFP8 half prefill tile is
exact only when a row's block exponents span ≤ 15 (packer must check; the bfloat tile has no such limit and is as
fast).
