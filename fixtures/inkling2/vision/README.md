# Inkling 2 vision fixtures

**Generated images and random weights only.** Made by hand with
`~/inkling2-test/.venv/bin/python -I tools/inkling_vision_fixture.py` (seed 20261124, CPU, about a second). Nothing
real was read: no checkpoint, no pack, no third-party image, nothing under `/opt`. The images are drawn by numpy
(gradients, a disc, stripes, noise) and encoded by Pillow 13.0.0 (libjpeg-turbo 3.2.0, libwebp 1.6.0) or by hand
(PNG bit depths and tRNS cases Pillow does not write). The reference is mlx-lm's `inkling2` processor and
`VisionModel` (`jundot/mlx-lm@0c4c991922`, MIT, © Apple; imported, not copied).

| file | what |
|---|---|
| `vision.json` | tiny tower config, seed, versions, SHA-256 of the 4 reference sources, every image (Pillow mode, size, tokens) |
| `images/` | 177 encoded inputs: 5 tower images (`tower_*.png`) and 172 format cases (PNG: RGB, RGBA, grey, grey+alpha, palette 1/2/4/8-bit with and without tRNS, 16-bit, tRNS on grey and RGB, interlaced; JPEG: 4:2:0, 4:2:2, 4:4:4, grey, quality 30, progressive, optimised tables, restart markers; WebP: lossy, lossless, each with and without alpha), each at 41 x 79, 97 x 53, 1 x 1 and 17 x 3 |
| `vision_weights.safetensors` | the tiny tower (hidden 128, 2 layers, 4 heads x 32, MLP 512, merge 2, position grid 6, projector 512 → 256 → 128), checkpoint names `model.visual.*`, BF16 |
| `vision_trace.safetensors` | `img.<name>.rgb` U8 (Pillow's decode as `load_image` returns it) for every image; `img.tower_<name>.pixels` F32 (`preprocess_image`); `tower.<name>.<stage>` F32 for the 5 tower images: patches (not for `wide`), pos, embed, ln_pre, layer0, layer1, proj_in, rows |

Read by `crates/model-inkling2/tests/vision_{preprocess,twin,gpu,scratch}.rs`. After remaking, re-run
`cargo test -p model-inkling2`.

| file | SHA-256 |
|---|---|
| `vision_weights.safetensors` | `1e13c4ff0360f9f0d78e25c1cb96d8317fdf6a34227b793c3b0325c337770794` |
| `vision_trace.safetensors` | `06f158cb0270074c9d4c6112ce04d354432deba2f684826509db232d63c8a746` |
| `vision.json` | `b795f6ef363a8233952307c17133699fa2cdc0b4a219a8dcc45dec53aa335a81` |
