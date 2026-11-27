# Inkling 2 forward notes

2026-11-24. The Inkling 2 text forward checked line by line against the reference it summarises,
mlx-lm `mlx_lm/models/inkling2/{model,layers,checkpoint,config}.py` at `jundot/mlx-lm@0c4c991922` (SHA-256
of each file in `fixtures/inkling2/inkling2_tiny.json`). Where they disagree the
reference wins. The CPU twin (`crates/model-inkling2/src/twin/`) implements the reference, and the tiny fixture
(`fixtures/inkling2/`, random weights, made by `tools/inkling_fixture.py`) holds it to it.

**No difference changes §5's arithmetic.** The plan is right on every formula. The points below make it more exact,
and one ordering fact (U3) needs stressing.

## U3: conv tap order: closed for the reference (T7 checks the pack)

The two convs use **opposite** tap orders:

| conv | weight in the checkpoint | tap `i` multiplies | where |
|---|---|---|---|
| static (sliding visits' K and V, every `attn_sconv` / `mlp_sconv`) | `(C, 1, 4)` | `input[t − 3 + i]`: **oldest first**, tap 3 on the current row | `checkpoint.py` swaps axes 1 and 2 for MLX's `Conv1d` `(C_out, K, C_in/groups)`; `ShortConvolution` runs it over `[tail (3 rows); x]` |
| dynamic (full visits' K and V) | `static_w (4, C)` + `weight_proj (H·4, D)` | `input[t − i]`: **newest first**, tap 0 on the current row | `DynamicShortConvolution`: `windows[..., lag] = window[K−1−lag + t]`; dynamic weights reshaped `(H, 1, K)`, so `weight_proj` row `h·4 + lag` |

Both add the current input once more and divide: static by √(4+1), dynamic by √(2·4+1) = 3. The tail is the
last 3 **inputs** (before the conv), zeros at a context's start. Tests `static_conv_tap_order_is_caught` and
`dynamic_conv_lag_order_is_caught` reverse each order and the comparison misses the bar by a factor of about 10⁴.
Pack headers confirm these layouts: `k_sconv.weight` BF16
`[1024, 1, 4]` on sliding layers, `k_sconv.static_w` `[4, 1024]` and `weight_proj` `[32, 2304]` on full ones.

## U11: two config keys the reference does not read: closed

`BaseModelArgs.from_dict` (`mlx_lm/models/base.py:14-21`) keeps only the keys a dataclass declares. Neither key
is declared, so both are dropped:
- `vision_config.temporal_patch_size: 2`: `VisionArgs` has no such field. The patch embedding is
  `C·p² = 3·20·20 = 1200` wide (`vision.py:43`); the pack's `patch_embedding.weight` is `[1024, 1200]`. One frame,
  no temporal patching. T14 reads it the same way.
- `text_config.attn_res_normalize_values: true`: `TextArgs` has no such field. The reference always normalises the
  depth-attention values: each block is `rms(x)` and the partial is `rms(·)` (`layers.py` `DecoderLayer.__call__`,
  `model.py` `_run_loop` and the final read). That is what `true` would mean, so nothing is lost.

Other text keys dropped the same way, all consistent with the reference's fixed behaviour: `use_value_norm_no_gamma:
true` (V norm has no weight), `q_bias` / `o_bias: false` (no biases), `use_gate_bias: true` (the router bias is
there), `n_shared_experts: 0`, `loop_config.is_varloop: false`, `model_max_length`. T1's admission should still
refuse other values of these keys by name (§4.1), since the reference would silently ignore them.

## Where §5 is less exact than the reference

1. **§5.4 dynamic taps.** "`static_w[lag]` + `weight_proj(…)` as 8 heads × 4 lags (shared across a head's 128
   channels)": only the `weight_proj` part is shared across a head's channels. `static_w[lag]` is per channel
   (`static_weight.T.reshape(H, C/H, K)`), so tap(c, lag) = `static_w[lag][c] + weight_proj(k_n)[h(c)·4 + lag]`.
2. **Sliding visits' geometry and bias extent** come from their own keys: `swa_num_attention_heads`,
   `swa_num_key_value_heads`, `swa_head_dim`, and the relative extent is `sliding_window_size` (not
   `rel_extent`), so a sliding layer's `rel_logits_proj` is `d_rel × window`. In Inkling 2 Mini all equal the full
   values (24, 8, 128, 1024), so §5's numbers hold. The bias-zero rule beyond the extent therefore only ever fires
   on full visits.
3. **Epsilons.** The unweighted norms (the stream before each depth read, the bank's partial, the message gates'
   inputs, the final read's partial) use `unweighted_rms_norm`'s fixed default 1e-6. The V norm and every
   weighted norm use `rms_norm_eps`. Both are 1e-6 in the real config, so this matters only if a config changes.
4. **Router normalisation.** `Σ s` in §5.6 is over the 8 **selected** experts:
   `s[idx] / (Σ_{i∈idx} s[i] + 1e-20) · route_scale`.
5. **Order inside a visit.** The block row `n = rms(x)` joins `blocks` after the attention and before the expert
   step's depth read: the attention input reads the blocks without it, the expert input reads them with it.
   (§5.3 implies this order.)
6. **Message read and the bank.** Messages for core layer `i` are `depth(bank_blocks, bank_partial,
   message_query[i])` with 4 queries, computed per token before that layer runs. `bank_blocks` =
   `blocks[len(prelude blocks) + 1:]` of the previous pass, which is `[b12]` in the real model, as §5.2 says. The
   checkpoint stores `cross_pass_queries` rows `[query, mlp]` and `cross_pass_kv_queries` rows `[key, value]`
   per looped layer. `checkpoint.py` reorders them to `[q, k, v, mlp]`.
7. **Experts in the original checkpoint.** mlx-lm's `Experts` says the `w13` rows **alternate** gate, up ("as in
   the checkpoint": `gate_up[..., 0::2]` is gate). In `hrnax-v1` packs, experts are stored as stacked fused
   `gate_up` and `down` tensors (`model.layers.{l}.mlp.experts.{gate_up,down}_proj.{q,s}`), rotated and quantized per row.
8. **Precision.** The reference keeps the residual stream, convs, depth reads, router and SwiGLU in FP32 and casts
   to the weight dtype around the linears. The twin computes everything in FP64 (§5's note: precision is EI's).

## The fixture and the twin

- Tiny model with the real structure: hidden 128, 8 layers, block 2, core 2..6 run 3 times (16 visits), full
  layers 1, 5, 7 (the last of a block, like 5, 11, 17, 23), window 6 < relative extent 10 < prompt `a` (14
  tokens; prompt `b` has 9), τ active from position 4, 8 experts top 2, vocabulary 256 cut to 250. Soft caps and
  clips are set low so each is active.
- The weights are written under checkpoint names and layouts and go through mlx-lm's own `sanitize`, so the
  fixture also pins the renames: query `N` → layer `N+1`, the conv transpose, the message reorder. Experts are per
  expert `gate_proj` / `up_proj` / `down_proj` for the unquantized tiny fixture.
- Recorded on the CPU device, where mlx-lm takes its reference paths: `_attention_reference` for chunks, the fused
  `scaled_dot_product_attention` with sinks for single rows. 2,560 keys: every module output of §5.2–§5.6 per
  visit, the new K/V rows, and the 4 conv tails after each prompt, for 2 prompts × {one chunk, token by token}.
- **Noise floor.** The reference's own FP32 rounding spreads chunk and token mode by up to 1.3e-5 relative RMS
  (at `a.chunk.v15.tail.2`). Over 16 visits of random weights it grows about 1.3× per visit and depends strongly
  on the draw: 4.9e-5 with depth queries of std 1.0, and 2.4e-4 on seed 7. The generator therefore uses depth
  queries of std 0.5 and smaller message gates, and asserts the spread is under 1e-4 before it writes anything.
  MLX's float64 on the CPU is no way out: its `rms_norm`, `exp`, `sigmoid`, `softmax` and SDPA round as FP32.
  This is also why the twin is FP64 and not built on `ops::cpu`'s FP32 twins: those model the GPU's rounding,
  and with another summation order they would have no margin left under the bar.
- Results (`cargo test -p model-inkling2 --test twin`): twin vs fixture worst relative RMS 1.15e-5 (`a.chunk`),
  9.6e-6 (`a.token`), 1.02e-5 (`b.chunk`), 4.3e-6 (`b.token`), against the bar of 1e-4; expert ids equal. Each
  perturbation moves its key by 0.16 to 3.75 and moves the logits past 1e-3. Distances:
  `print_variant_distances` (ignored; run with `--ignored --nocapture`).

| formula broken | key that misses | relative RMS |
|---|---|---|
| static conv tap order | `v0.self_attn.k_sconv` | 1.18 |
| dynamic conv lag order | `v1.self_attn.k_sconv` | 1.24 |
| sigmoid takes the capped gate | `v0.mlp` | 0.192 |
| relative bias not zero at distance ≥ extent | `v1.self_attn.o` (prompt `b`, which never reaches the extent, is unmoved) | 0.185 |
| no restart of the stream at block boundaries | `v0.r` | 3.75 |
| messages in checkpoint order `[q, mlp, k, v]` | `v6.k_message_gate` | 0.158 |
| passes 2 and 3 not restarted from the prelude | `v6.x` | 1.43 |
| no sink logit | `v0.self_attn.o` | 0.413 |

To remake the fixture: `~/inkling2-test/.venv/bin/python -I tools/inkling_fixture.py` (CPU only, a few seconds,
random weights, no download, nothing real read). Re-run the tests afterwards. The file hashes are in the json.
