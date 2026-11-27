# HR-NAX pack format v3 (`hrnax-v3`)

2026-11-27, Plan N (`plans/PLAN-hrnax-N-C.md` §1 in the Hivengine workspace). v3 extends v1 by one idea: a layer
may carry the **release's own expert bytes** (NVFP4 / MXFP8), copied unchanged under their release names, and its
attention may be the release's **BF16** weights. Everything else is v1. Legacy v1 packs load unchanged.

Code: `crates/hrnax-format` (admission), `crates/hrnax-ref/src/spec.rs` (config schema, manifest, byte budget),
`tools/hrnax/native_pack.py` (packer). Kernel facts: `docs/HRNAX-N0-gate.md`.

## 1. `config.json` → `quantization_config`

```json
{
  "quant_method": "hrnax", "format_version": 3,
  "scale_granularity": "per_row", "rotation": "h128_p_h128", "mid_riser": true, "act_dtype": "float16",
  "int8_embed": false,
  "expert_tiers": ["nvfp4", "...", "mxfp8"],
  "attn_tiers": ["t8", "...", "t8"],
  "source": {"repo": "thinkingmachines/Inkling-2-Mini",
             "files": {"model-00001-of-00001.safetensors": "<sha256>"},
             "base_pack": {"model-00001-of-00004.safetensors": "<sha256>"}}
}
```

- `format_version` 1 or 3; anything else is refused. v1 must not carry `expert_tiers`, `attn_tiers` or `source`.
- v3: `expert_tiers` and `attn_tiers` give one tier per text layer, equally long, non-empty.
  `expert_tiers` ∈ `t4 | t8 | nvfp4 | mxfp8`; `attn_tiers` ∈ `t8 | bf16`. An unknown string is a parse error.
  `t8_expert_layers` must be absent (the list says it).
- `int8_embed: true` is still refused (waits for Phase A).
- `source` is provenance only (not checked at admission): release repo, SHA-256 of each source file, and
  optionally of each base-pack file.

## 2. Tensors per layer `model.llm.layers.{l}`

| tier | tensors |
|---|---|
| expert `t4` / `t8` | v1 bank: `mlp.experts.{gate_up,down}.hrq_{w,s,su}` |
| expert `nvfp4` | `mlp.experts.w13_weight` U8 `[E, 2I, H/2]`, `w13_weight_scale` F8_E4M3 `[E, 2I, H/16]`, `w13_weight_amax` F32 `[E]`, `w13_weight_outer_scale_denominator` F32 `[1]`; the same four for `w2` with `[E, H, I/2]`, `[E, H, I/16]` |
| expert `mxfp8` | `mlp.experts.w13_weight` F8_E4M3 `[E, 2I, H]`, `w13_weight_scale` U8 (E8M0) `[E, 2I, H/32]`; `w2_weight` `[E, H, I]`, `w2_weight_scale` `[E, H, I/32]`. No amax / denominator. |
| attention `t8` | v1: `attn.{wq_du,wk_dv,wv_dv,wr_du,gate_attn,wo_ud}.hrq_{w,s}`, shared `su` groups, `wo_ud.hrq_su` |
| attention `bf16` | `attn.{wq_du,wk_dv,wv_dv,wr_du,gate_attn,wo_ud}.weight` BF16 `[N, K]`, no `hrq_*` tensor in that layer's attention |

Inkling 2 Mini: E = 128, H = 2304, I = 1152. `H` and `I` must be multiples of 128.

**Values.**
- NVFP4: `w = E2M1(code) × E4M3(scale) × g[e]`, with `g[e] = amax[e] / denom` as **one IEEE f32 division**.
  `amax` and `denom` are stored raw; `g` is computed at load (`NativeBankGroup::global_scales`).
  Codes: low nibble = even `k`. `w13` rows: even = gate, odd = up.
- MXFP8: `w = E4M3(code) × 2^(E8M0 − 127)`.
- E4M3 is OCP `e4m3fn` (no infinities; `0x7F` and `0xFF` are NaN).
- Router `mlp.gate.weight` (BF16 `[E, H]`) and `mlp.gate.bias` (F32 `[E]`) keep release names and expert order.
  No permutation.

## 3. Admission (`hrnax-format`, fail closed)

- **Version gate.** Native expert tensors and BF16 attention are admitted only under a valid
  `format_version: 3` config whose tier for that layer matches the storage. Without a config (storage-only,
  `HrnaxPack::open_storage_only`) or with v1, they are refused `BadConfig`. `hivengine admit --headers-only` now
  reads `config.json` too (the gate) and skips only the value checks. It falls back to storage-only when there is
  no `config.json`.
- **Layout.** In v3, every declared layer `0..n` must have its declared expert bank and all six attention
  linears in the declared tier. A bank or linear for a layer past `n` is refused (`BadConfig`).
  Missing ones are `layout_errors` (`Admission::ok()` is false).
- **Unknown leaves** under a `*.experts` prefix (e.g. a `w13_weight_scale_2`) are refused `UnexpectedTensor`.
- **Values** (`AdmitPolicy::v1()`; off in `AdmitPolicy::headers_only()`):
  - every `hrq_s` finite and > 0 (`BadScaleValue`);
  - every `hrq_su` finite and ≠ 0 (sign allowed) (`BadSuValue`);
  - NVFP4: `denom` finite > 0, every `amax` finite > 0, every `g` finite > 0, no E4M3 NaN byte in block scales;
  - MXFP8: no E4M3 NaN byte in codes, every E8M0 byte in `10..=246` (Gate N0 kernel range).
  - Native failures are refused `BadNativeValue`.
- **MXFP8 wide rows.** Per row (`e × N + n`), admission records whether the E8M0 exponents span more than
  15 (`NativeBankGroup::{w13,w2}_wide_rows`, `Summary::mxfp8_wide_rows`). The half prefill tile is exact only
  up to 15; the engine uses the bfloat tile (same speed) for those rows.

`Summary` adds `nvfp4_expert_banks`, `mxfp8_expert_banks`, `native_code_bytes`, `native_scale_bytes`,
`native_global_bytes`, `dense_bf16_groups`, and `dense_bf16_bytes` (also counted in `plain_bytes`, since BF16
attention weights have tensor class `Plain(BF16)`). It also adds `mxfp8_wide_rows`. `total_bytes` covers
everything admitted.

## 4. Packer and cross-language check

`tools/hrnax/native_pack.py` (stdlib only) builds a v3 pack from a v1 pack plus the release:
- copies the release expert tensors byte for byte;
- checks every plain tensor of the v1 pack byte-identical (SHA-256) to the release tensor of the same name,
  router included, then copies it;
- keeps the v1 pack's `.hrq_*` tensors (T8 attention, T8 head); `--attn-bf16 0-17` takes the release BF16
  attention for those layers instead;
- fails if any release tensor would be lost;
- writes `hrnax_v3_tensors.json` (SHA-256 + origin of every tensor) and `SHA256SUMS.txt`.

`crates/hrnax-format/tests/python_pack.rs` (in `./check.sh`) runs the packer on toy inputs and admits the
result through `HrnaxPack::open`: exact `expected_manifest_v3`, release bytes unchanged.

**F6 prefix cache key.** `serve::inkling_prefix_disk::pack_digest` now hashes shard **contents**, not only
headers. Pieces of 256 MiB are hashed in parallel. Packs with equal headers but different weights never share
prefix state.

## 5. The N0 pack (Inkling 2 Mini)

A v1 base pack with its 24 expert banks replaced by the release's bytes:
`expert_tiers` = 20 × `nvfp4` + 4 × `mxfp8`, `attn_tiers` = 24 × `t8`. T8 head, BF16 embed, and the plain and
vision tensors are unchanged. Exact bytes (`hrnax-ref` test `inkling2_mini_n0_v3_budget_and_json`):

| part | bytes |
|---|---:|
| NVFP4 experts: 20 × (128 × 4,478,976 + 2 × 129 × 4) | 11,466,199,200 |
| MXFP8 experts: 4 × 128 × 8,211,456 | 4,204,265,472 |
| everything else (v1 default) | 2,749,382,784 |
| **total** | **18,419,847,456 B = 17.155 GiB** |
