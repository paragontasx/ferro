# Fixtures of `crates/dflash/tests`

- `inkling2-mini-dflash2.config.json`: the `config.json` of `incoai/Inkling-2-Mini-DFlash2`
  (https://huggingface.co/incoai/Inkling-2-Mini-DFlash2, repo commit `4f9088ea66c21f2b99ed657d1941c306b03e84d2`),
  byte for byte (SHA-256 `d094e435eb939e01fca6297f637c5af35e3da4b552f8e1ab0a181cd278a1cefa`). Licensed under the
  Apache License 2.0 by its authors. Fetched without a token on 2026-11-24.
- `inkling2-mini-dflash2.header.tsv`: the tensor names, dtypes and shapes from the same repo's `model.safetensors`
  header (read by HTTP range: the 8-byte length and the JSON header only). No tensor data, nothing derived from the
  weights.

Attribution is recorded in `NOTICE`.
