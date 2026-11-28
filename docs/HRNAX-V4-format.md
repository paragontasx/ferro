# `hrnax-v4` Format Specification (HR-NAX Speed v1 & N1-Zipf)

`format_version: 4` extends `hrnax-v3` as a strict superset with two new capabilities designed for Apple Silicon M5 Max memory-bandwidth-bound decode without altering `hrnax-v1` or `hrnax-v3` validation rules:

1. **4-bit quantized attention layers (`AttnTier::T4`)**
   - In `quantization_config.attn_tiers`, any layer `l` may declare `"t4"` in addition to `"t8"` and `"bf16"`.
   - `SpeedV1` on Inkling 2 Mini assigns `"t8"` to layers `0..18` and `"t4"` to the final 6 attention layers `18..24`.
   - Storage layout mirrors `T4` dense linears under `model.llm.layers.{l}.attn.<proj>`:
     - `<base>.hrq_w`: `U8 [out_features, in_features / 2]` (packed two's-complement signed 4-bit `[-8, +7]`, low nibble = even `k`, high nibble = odd `k`).
     - `<base>.hrq_s`: `F16 [out_features]`, finite and strictly positive (`> 0`).
     - `<base>.hrq_su` (or shared `in` / `q_in` / `k_in` / `v_in` `.hrq_su`): `F16 [in_features]`, finite and non-zero.
   - `format_version: 1` and `format_version: 3` continue to refuse `AttnTier::T4`.

2. **Frequency-sorted Zipf split output unembed head (`HeadTier::ZipfT8T4`)**
   - Declared via `"head_tier": "zipf_t8_t4"` and `"head_t8_rows": N8` (positive multiple of `128`, strictly `< vocab_size`).
   - On Inkling 2 Mini (`vocab_size = 201,024`, `hidden_size = 2,304`), `SpeedV1` sets `N8 = 16,384` and `N4 = 201,024 - 16,384 = 184,640`, pinning special/control/tool/punctuation/ASCII tokens plus top frequent subwords into the `T8` split and placing long-tail tokens into `T4`.
   - Tensor group under `model.llm.unembed`:
     - `model.llm.unembed.hrq_w_t8`: `I8 [N8, hidden]` (`T8` hot rows)
     - `model.llm.unembed.hrq_s_t8`: `F16 [N8]`
     - `model.llm.unembed.hrq_w_t4`: `U8 [N4, hidden / 2]` (`T4` cold rows)
     - `model.llm.unembed.hrq_s_t4`: `F16 [N4]`
     - `model.llm.unembed.hrq_su`: `F16 [hidden]` (shared pre-rotation `su`)
     - `model.llm.unembed.hrq_vocab_perm`: `U32 [vocab_size]` (exact bijection over `0..vocab_size` mapping row `r` -> canonical token ID `perm[r]`).
   - Exact Inkling 2 Mini byte accounting (`vocab_size = 201,024`, `hidden_size = 2,304`):
     - `16,384 * 2,304` + `16,384 * 2` + `184,640 * 1,152` + `184,640 * 2` + `2,304 * 2` + `201,024 * 4` = **`251,664,768 B`** (`0.234 GiB`), saving **`-45.71%`** (`-202.1 MiB` / `-211,901,184 B`) per token step over the `T8` unembed head (`463,565,952 B`).

3. **Optional `kv_dtype` hint**
   - `quantization_config.kv_dtype` (`"f16" | "bf16" | "f32"`) may be recorded in `format_version: 4` packs (`SpeedV1` omits or sets `"f16"`, reserving Option A `f32/f32` for packs with `AttnTier::Bf16`).

4. **Strict admission guarantees (`hrnax-format`)**
   - `hrq_vocab_perm` is checked for `Dtype::U32`, exact length `[N8 + N4]`, and full `0..vocab_size` bijection (`BadPermValue` on duplicates, out-of-range IDs, wrong dtype/shape).
   - Mixing Zipf tensors (`hrq_w_t8`, `hrq_w_t4`, `hrq_vocab_perm`) with legacy `model.llm.unembed.hrq_w` / `.weight` is refused (`MixedBankTier`).
   - `format_version: 4` remains a strict superset of `v3`, so `N1-Zipf` (`Nvfp4`/`Mxfp8` experts + `Bf16` attention + `ZipfT8T4` head) is admitted identically.
