# EI drafter notes: the exact forward of Inkling-2-Mini-DFlash2 (T12; closes U6, answers U7)

2026-11-24, branch `ei-t12`. Written from the sources before any code. Nothing was downloaded except the
drafter's `config.json`, `sglang_inkling_dflash2.py` and the **header** of `model.safetensors` (8,760 bytes, by
HTTP range, no token). No weights were read.

## Sources (read, not pasted; licences in brackets)

| Tag | Source |
|---|---|
| `D` | SGLang `python/sglang/srt/models/dflash.py` @ `f4858fcf` (Apache-2.0) |
| `U` | SGLang `srt/speculative/dflash_utils.py` @ `f4858fcf` |
| `W` | SGLang `srt/speculative/dflash_worker_v2.py` @ `f4858fcf` |
| `I` | SGLang `srt/models/inkling2.py` @ `f4858fcf` |
| `C` | SGLang `srt/configs/inkling.py` @ `f4858fcf` (the text config `Inkling2ModelConfig` derives from) |
| `P` | `incoai/Inkling-2-Mini-DFlash2` `sglang_inkling_dflash2.py` @ repo `4f9088ea` (Apache-2.0) |
| `H` | the same repo's `config.json` and `model.safetensors` header (81 tensors, 989,966,848 B, all BF16) |
| `Z` / `ZM` | `z-lab/dflash` `dflash/model.py` / `dflash/model_mlx.py` @ `07ebd93` (MIT) |

Line numbers are of those files at those commits.

## 1. The config (H)

`DFlash2DraftModel`, `model_type qwen3`, 5 layers, all `sliding_attention`, `is_causal false`, hidden 2304,
32 query / 8 key-value heads × 128, MLP 6912 SiLU, RMS eps 1e-6, `attention_bias false`, `rope_parameters
{rope_theta 10000, rope_type default}`, `sliding_window 2048`, `vocab_size 201024`, `tie_word_embeddings false`.
`dflash_config`: `block_size 8`, `conv_group_size 16`, `conv_kernel_size 2`, `final_logit_softcapping 30.0`,
`mask_token_id 200056`, `selector_rank 256`, `selector_softcap_mode after_correction`, `selector_top_k 16`,
`target_layer_ids [5, 23, 41, 48]`. No `output_multiplier` (default 1.0, U:705), no `attention_value_scale`, no
sink bias, no `mask_embedding.pt` in the repo (the file list is `config.json`, `model.safetensors`,
`sglang_inkling_dflash2.py`, README, a figure), so W:1714–1774 merges nothing.

## 2. Tensors (H): 81, all BF16, `[out][in]`

```text
fc.weight                                        [2304, 9216]
hidden_norm.weight, norm.weight                  [2304]
candidate_selector.hidden_projection.weight      [256, 2304]
candidate_selector.predecessor_codebook          [201024, 256]     (no ".weight"; Z:630–636 maps it)
candidate_selector.successor_codebook            [201024, 256]
layers.{0..4}.input_layernorm.weight             [2304]
layers.{0..4}.post_attention_layernorm.weight    [2304]
layers.{0..4}.self_attn.q_proj.weight            [4096, 2304]
layers.{0..4}.self_attn.k_proj.weight            [1024, 2304]
layers.{0..4}.self_attn.v_proj.weight            [1024, 2304]
layers.{0..4}.self_attn.o_proj.weight            [2304, 4096]
layers.{0..4}.self_attn.q_norm.weight            [128]
layers.{0..4}.self_attn.k_norm.weight            [128]
layers.{0..4}.mlp.gate_proj.weight               [6912, 2304]
layers.{0..4}.mlp.up_proj.weight                 [6912, 2304]
layers.{0..4}.mlp.down_proj.weight               [2304, 6912]
layers.{0..4}.attention_conv.base_kernel         [2, 2, 2304]      [side][tap][channel]
layers.{0..4}.attention_conv.kernel_projection.weight  [576, 2304] 576 = 2 sides × 2 taps × 144 groups
layers.{0..4}.mlp_conv.base_kernel               [2, 2, 2304]
layers.{0..4}.mlp_conv.kernel_projection.weight  [576, 2304]
```
3 + 3 + 15 × 5 = 81. Sum 989,966,848 B. The drafter has no embedding and no head of its own (D:1908–1910).

## 3. The context path (one committed token at absolute position `p`)

1. **Taps.** The target captures, per token, the residual stream **entering** visits 5, 23 and 41
   (`state.partial`, I:283–285) and the output **after the final norm** (id 48 = the number of visits, I:286–289;
   P:39–57 makes the last id mandatory). Each is cast to the head's dtype, BF16 (I:285, 289). They are
   concatenated on features **in capture order** (Z:37–43 `torch.cat(..., dim=-1)`; the packer appends in visit
   order, I:284–289): `t = [tap5 | tap23 | tap41 | tap48]`, 9,216 values.
2. `enc = hidden_norm(fc(t))`, an RMS norm with weight, eps 1e-6 (D:1340–1366; `fc` has no bias, D:1278–1280).
3. For each layer `l`: `k = k_proj_l(enc)`, `v = v_proj_l(enc)` (D:616–642, the K/V slice of the fused QKV);
   `k` is RMS-normed **per head** with `k_norm_l` (D:644–647), then rotated at position `p` (D:649–653);
   **`v` is neither normed nor rotated** (W:2592–2594; v_scale is None, D:597–598). Both go to layer `l`'s cache.
   A context row depends on that token's taps and position only; nothing of it runs through the layers.
4. **RoPE** (D:423–449): full width (`rotary_dim = head_dim = 128`), NeoX "rotate half" (`rope_is_neox_style`
   defaults to true, D:435–439; Z:331–337 uses `rotate_half`), θ = 10000, positions absolute. For pair `i < 64`: `inv_freq_i = θ^(−2i/128)`,
   `a = p · inv_freq_i`, `x'_i = x_i cos a − x_{i+64} sin a`, `x'_{i+64} = x_{i+64} cos a + x_i sin a`.
5. **The ring.** Sliding layers get `window_left = sliding_window − 1 = 2047` (U:338–355). SGLang's worker may
   keep the full context and let the attention window hide old rows (W:1583–1601 when a compact window is set);
   z-lab MLX crops the context to `sliding_window − 1` rows (ZM:170–178, `RotatingKVCache(max_size=2047)`,
   ZM:371–380). Both are the same function: **a query at
   position `q` sees a context key at position `k` iff `q − k < 2048`** (Z:157–171, ZM:196–203), so keeping the
   last 2,047 committed positions loses nothing. Row 0 of a block (at `P`, the anchor's position) sees all 2,047;
   row `t` sees the newest `2047 − t`.

## 4. The block path (one round)

1. **Inputs.** `ids = [root, mask × 7]`, mask = 200056 (W:3248–3249); positions `P + 0..7` where `P` = the number
   of committed tokens = the root's position (W:3250–3254, `prefix_lens + offsets`). Rows are the **target's input
   embedding**: `get_input_embeddings()` (W:289–298, 3274), which for Inkling is `embed_norm(embed_tokens(ids))`
   (I:257–263). The noise scale is 1.0 (Inkling defines no `get_dflash_noise_embedding_scale`, W:692–696). The mask
   row is the target's own row 200056, normed like any other.
2. **Per layer** (D:1078–1139; the unfused path is the definition, the fused kernels are equal by construction):
   ```text
   n   = input_layernorm(x)                                  RMS norm, weight, eps 1e-6
   c   = kernel_projection_attn(n) → [rows][2 sides][2 taps][144 groups]      (D:1011–1013)
   a   = conv(n, c[side 0], base_attn[0])                    "prepare" (D:996–1017)
   q,k,v = q_proj(a), k_proj(a), v_proj(a)
   q,k = RoPE(head_rms(q, q_norm), P+t), RoPE(head_rms(k, k_norm), P+t);  v raw   (D:586–596)
   o   = attention(q; ring_l ++ block (k, v)), scale 1/√128, GQA 4 query heads per KV head
   o   = o_proj(o)
   h   = x + conv(o, c[side 1], base_attn[1])                "finish", then the residual add (D:1124–1127)
   n2  = post_attention_layernorm(h)
   c2  = kernel_projection_mlp(n2)
   f   = conv(n2, c2[side 0], base_mlp[0])
   m   = down_proj(silu(gate_proj(f)) · up_proj(f))          (D:839–898; gate is the first half of gate_up)
   x   = h + conv(m, c2[side 1], base_mlp[1])                (D:1133–1139, then the next layer's add+norm)
   ```
   Both coefficient sets of a sublayer come from **one projection of that sublayer's normed input** (D:996–1017).
3. **The two-tap grouped conv** (D:901–914, Z:478–512): channel `ch` is in group
   `g = ch / 16` (144 groups); `coef[t][tap][ch] = base[side][tap][ch] + delta[t][side][tap][g]`;
   `out[t][ch] = coef[t][0][ch] · in[t][ch] + coef[t][1][ch] · in[t−1][ch]`, with `in[−1] = 0`: the shift is
   **inside the block only** (`position = row & (block_size − 1)`, tap 1 is zero at row 0, D:906–913). The base
   kernel is initialised to identity on tap 0 (D:951–954), so an untrained conv is the identity.
4. **Attention.** Not causal: `is_causal false` gives `ENCODER_ONLY` (D:327–333, 352–357), so block rows see each
   other in **both directions**; the context window of §3.5 applies to ring keys. No sink, no value scale.
5. **Final norm**: `norm(x)` (D:1451–1460). The forward returns hidden states, not logits.
6. **Readout** (W:1869–1923, 304–316; D:1929–1950, 250–321, 150–183): row 0 (the anchor) is dropped
   (`pred_hidden = draft_hidden[:, 1:]`, W:1887; W:412). For each of the 7 rows `h_t` (t = 1..7):
   logits = `h_t · W_headᵀ` over the **first `valid_vocab` rows** of the **target's** head (D:172–178,
   `weight[:num_org]`; P:116–131 sets `num_org = min(org, valid_vocab)`); then the top 16 (D:300–313, radix top-k at TP1).
   **`valid_vocab` = 200,058** for Inkling: P:45–46 returns `text_config.vocab_size`, and SGLang's text config sets
   `vocab_size = unpadded_vocab_size` when it is smaller than the padded size (C:128–140); the pack says
   `vocab_size 201024, unpadded_vocab_size 200058`. The target's own logits processor masks the same tail
   (I:207). **Plan §9.1 says 201,024: that is the padded storage size, not the valid vocabulary.**
7. **Unary logits**: the 16 values, as FP32, times `output_multiplier` (1.0). In `after_correction` mode the soft
   cap is **not** applied here (P:104–106 guards D:1925–1926).
8. **The selector** (D:1763–1821, 1729–1751): `Hp_t = hidden_projection(h_t)` [256]. For draft slot `s = 0..6`
   (hidden row `t = s + 1`) and candidate `c`:
   ```text
   pred(0, ·)  = the anchor (root) id                          (D:1743–1747: the anchor id repeated 16 times)
   pred(s, p)  = cand[s−1][p]                                   for s ≥ 1
   score[s][p][c] = unary[s][c] + Σ_r  A[pred(s,p)][r] · Hp_{s+1}[r] · B[cand[s][c]][r]      (D:1746–1751)
   ```
   `A` = `predecessor_codebook`, `B` = `successor_codebook`, both `[201024][256]`.
9. **Soft cap after the correction** (P:93–115): `score ← 30 · tanh(score / 30)`, applied to **every** entry of
   the lattice, after the edge is added. (`before_correction`, SGLang's default and z-lab's only mode, caps the
   unary logits and then adds the edge: a different function; the drafter was trained with `after`.)
10. **The best path** (D:1823–1882, greedy rows; Z:524–547): `c_0 = argmax_c score[0][0][c]`
    (all 16 predecessor rows of slot 0 are the anchor), then `c_s = argmax_c score[s][c_{s−1}][c]` for
    s = 1..6, following the maps (D:1754–1760). Draft token `d_{s+1} = cand[s][c_s]`. Greedy only: the walk is a
    chain, each step depends on the previous choice only, so the best path of length `m` is the first `m` steps of
    the best path of length 7, and a round can cut it to `m ≤ 7`.

## 5. What EI does differently from SGLang (and why that is allowed)

- **Path choice is always greedy (argmax).** SGLang samples the path at the request's temperature and verifies by
  rejection sampling with the selector's `q` (D:1823–1882, W:1925–1967). EI verifies a chain against the target's
  own chooser and keeps only exact matches (EI-D8, §9.4), so the drafter's proposal never changes output and the
  argmax path is simply the likeliest proposal.
- **Numerics are free** (E6 §5.2): the drafter cannot change an output byte. EI's numerics are fixed by its own
  CPU twin (§8 below), which T13's GPU forward must match.
- **Ties.** Top-16 is ordered by value descending, then id ascending; the walk's argmax takes the lowest candidate
  index on ties.

## 6. Inkling 2 Mini DFlash2 parameters (`Pin::INKLING2_MINI`)

| Parameter | Inkling 2 Mini |
|---|---|
| taps | 4 × 2304 (9,216): residual **entering** visits 5, 23, 41, plus the output **after** the final norm (id 48) |
| `fc` | 9216 → 2304 |
| block input | the target's **normed** embedding, `embed_norm(embed(ids))` |
| mask id | 200056 |
| hidden / MLP / heads | 2304 / 6912 / 32 q, 8 kv × 128 |
| RMS eps / vocab rows | 1e-6 / 201,024 |
| conv groups | 144 (576 rows) |
| head readout | the first **200,058** rows only |
| soft cap | 30, **after** the correction, on every lattice score |
| selector | lattice with `unary + edge`, then soft cap; greedy best path / tree verify |
| ring bytes per token | 20,480 (5 layers × K,V × 8 × 128 × 2 B) |
| window, block, taps per conv, rank, top-k, RoPE θ | 2048, 8, 2, 256, 16, 10000 |

In the crate the drafter-side figures are a `config::Pin` (`Pin::INKLING2_MINI`) and
the target-side ones are `TargetFacts`.

Everything in the `DraftTarget` trait (crate `dflash`, `target.rs`) is exactly that list: tap ids and width,
hidden, vocab rows, valid vocabulary, mask id, soft cap rule, embedding kind, plus `embed` and `head_logits`.

## 7. Plan items closed

**U6 (drafter details not in §9).** RoPE: NeoX rotate-half over all 128 dims, θ from config, absolute positions,
on q and k after the per-head norm; context K roped at its own position, V never. Conv group mixing: one dynamic
coefficient per 16-channel group added to a per-channel base, two taps, shift within the block only, prepare from
side 0 and finish from side 1 of the same projection of the sublayer's normed input. Selector edge:
`⟨A[pred] ⊙ Hp, B[cand]⟩` with the anchor as the first predecessor. Soft cap: after adding the edge, to the
whole score. Also found: `valid_vocab` is 200,058 (plan §9.1 says 201,024; §9.1's line is wrong, posted on the
board).

**U7 (a runnable reference on a Mac).** Yes, with a small harness; not run (no weights before G1).
- `z-lab/dflash` @ `07ebd93` ships a model class `DFlash2DraftModel` twice: PyTorch + transformers (Z:550–659;
  pinned `torch==2.13.0`, `transformers==5.15.0`, **Linux only** in its `pyproject.toml`:54–55) and MLX
  (ZM:328–423; `mlx==0.32.0`, `mlx-lm==0.31.3` on darwin-arm64, :56–57). Both load this checkpoint as published
  (Z:630–636 maps the two codebook names).
- Neither runs **this** drafter correctly as is, for three reasons: (1) both cap the unary logits **before** the
  correction (Z:599–605, ZM:402–408) and ignore `selector_softcap_mode`; (2) both feed the target's **raw**
  embedding (Z:135–138; ZM:351–369 binds mlx-lm's `embed_tokens`, which for Inkling is the bare `nn.Embedding`,
  the norm being separate in mlx-lm's `inkling2/model.py:37–54`); (3) neither limits the head to 200,058 rows.
  Their generate loops also cannot drive an Inkling target: the tap hooks index `layers[i]` (ZM:530–537), which
  does not match 48 looped visits, and id 48 is not a layer.
- **How it would run** (the MLX class, on the Studio, after G1): a ~40-line harness in a fresh venv with
  `mlx==0.32.x` (the Inkling venv `~/inkling2-test/.venv` already has mlx 0.32.4 and the mlx-lm fork with
  `inkling2`): load the drafter with `dflash.model_mlx.load_draft`; set `embed_tokens` to a callable computing
  `embed_norm(embed(ids))` from the original checkpoint; take taps from WR's captures (T8) instead of hooks; call
  `hidden_states(...)` for the block; do the readout in the harness (head rows `[:200058]`, top 16, edges with the
  class's `candidate_selector` weights, cap after the correction, argmax walk). Output: per round the 7 hidden
  rows, the candidates and the path, to compare with EI's twin (a report, not a byte bar; E6 §5.2).
- The PyTorch class would work the same way on Linux; on the Mac it needs torch, which no venv here has. Not
  pursued: the MLX one is the cheaper Mac reference.
- Weight download (`model.safetensors`, 0.92 GiB) waits for G1. Time spent on U7: about one hour of reading.

## 8. The twin's arithmetic (the contract T13's GPU forward meets)

Values are BF16 between operations, held in `f32`. Every FP32 operation goes through `ops::cpu::{fmul, fadd,
fdiv}` (flushed subnormals, no fused multiply-add), every rounding through `ops::cpu::round`.

| Step | Twin |
|---|---|
| linear | `ops::cpu::matmul` (lane-strided FP32 sum, `simd_sum`, one rounding to BF16) |
| RMS norm (with weight, also per head) | `ops::cpu::rms_norm`, eps from config |
| SiLU · up | `ops::cpu::silu_bf16(gate)`, then `BF16(silu · up)` |
| residual add | `ops::cpu::add` to BF16 |
| conv (fresh: `conv2tap`) | `coef = BF16(base + delta)`; `out = BF16(coef0 · x_t)`, then `out = BF16(out + BF16(coef1 · x_{t−1}))` for rows ≥ 1 |
| RoPE (fresh, in `block_attend` and the context encode) | `cos`, `sin` of `p · θ^(−2i/d)` computed on the host in f64 and rounded to f32 (the GPU reads the same table); `BF16(x_i·c − x_j·s)`, `BF16(x_j·c + x_i·s)` with `fmul`, `fadd` |
| attention (fresh: `block_attend`) | per head: FP32 dot ascending over 128 dims, `× 1/√128` (f32); keys in order ring oldest→newest, then block rows 0..7; max; `e = exp(s − max)` as f64 `exp` rounded to f32; sum ascending; `out = BF16(Σ e·v / Σ e)` |
| head logits | the target's (`DraftTarget::head_logits`), FP32 |
| top 16 (fresh: `top16_vocab`) | by `ops::cpu::order_key` descending, id ascending, over ids `< valid_vocab` |
| edges (fresh: `edge_scores`) | `Hp = matmul(hidden_projection, h)` to BF16; `w_r = BF16(A[pred][r] · Hp[r])`; `edge = Σ_r fmul(w_r, B[c][r])` in FP32, r ascending |
| score, cap, walk (host) | `fadd(unary, edge)`; cap = f32 of f64 `cap · tanh(x / cap)`; argmax lowest index on ties |

`exp` on the GPU (`precise::exp`) is within one ulp of the correctly rounded value but not bit-identical,
so the bar for `block_attend` is a tolerance, while every other step is bit-exact.

## 9. As built on the GPU (T13)

`crates/dflash/src/{ctx,forward,kernels,select,path}.rs`, shaders in `crates/dflash/msl/`. The GPU side of the target
is the subtrait `DraftTargetGpu<B>` (`embed_gpu`, `head_gpu`); T20 implements it for Inkling.

- **Ring** (`GpuRing`): one buffer `[layer][K, V][2047][kv_width]` BF16; position `p` lives at physical row
  `p % 2047`, so an append never moves a row and a crop is a change of `base`. 20,480 B per token on the real drafter
  (41.9 MB per request at 2,047 rows). `append` (taps BF16 `[n][9216]`, any `n`; only the last 2,047 are encoded),
  `cut(pos)`, `snapshot`/`restore` (a whole-buffer copy in a batch).
- **Round** (`GpuDrafter::draft`): one batch — embed `[root, mask × 7]` through the target, 5 layers (the last one
  only for rows `0..=m`; keys and values still cover the block), final norm, head over rows `1..=m` limited to
  `valid_vocab`, `top_vocab` (stretches of 4,096, then a merge; `topk_small`'s order at any n ≤ 524,288), hidden
  projection, lattice edges `[m][16][16]` — then on the host the cap and the argmax walk (`path::walk`).
- Results land in buffers the caller owns, never in scratch: a scratch view returns to the pool when its batch has
  run, and a read after that races any other batch on the pool (found by the tests run in parallel).
- **Bars met on the tiny drafter, both tiny targets**: bytes for the context path, `conv2tap`, `rope`, `silu_mul`,
  `ring_store`, `top_vocab` (n = 200,058, k 16, ties, NaN, ±0), the readout, the edges and the chain; `block_attend`
  within one BF16 ulp (measured 99.96% byte-equal); every layer and whole blocks at a relative RMS ≤ 2^-8 (measured:
  byte-equal); a block of one row is bytes by construction. Each fresh kernel was mutated and a test failed.
- First timing, tiny drafter only (a sanity figure, not a bar): one round (block of 8, m 7) GPU 0.21 ms, wall 0.93 ms
  on the Studio.
