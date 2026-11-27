# Inkling 2 tiny fixtures

**Random weights only.** Made by hand with `~/inkling2-test/.venv/bin/python -I tools/inkling_fixture.py`
(seed 20261124, CPU, a few seconds). Nothing real was read: no checkpoint, no pack, nothing under `/opt`. The
generator builds a tiny model with the real structure through the mlx-lm `inkling2` classes
(`jundot/mlx-lm@0c4c991922`, MIT, © Apple; imported, not copied) and records every intermediate of the text
forward for two prompts, as one chunk and token by token. `docs/inkling2-forward-notes.md` describes the model,
the key names and the FP32 noise floor (1.3e-5).

| file | what |
|---|---|
| `inkling2_tiny.json` | config, prompts, seed, mlx / mlx-lm versions, SHA-256 of the 4 reference sources and of the 2 data files |
| `inkling2_tiny_weights.safetensors` | 418 tensors under checkpoint names (`model.llm.*`): BF16 where the checkpoint is BF16, F32 for the queries and router bias; per-expert plain weights |
| `inkling2_tiny_trace.safetensors` | 2,560 tensors `<prompt>.<chunk\|token>.<v<visit>\|top>.<name>`: F32, expert ids I32 |

Read by `crates/model-inkling2/tests/twin.rs`. After remaking, re-run `cargo test -p model-inkling2`.

| file | SHA-256 |
|---|---|
| `inkling2_tiny_weights.safetensors` | `2a714a560b0fccc2eccbd607fa240575055157046cd6dba7f5f6904353b1796e` |
| `inkling2_tiny_trace.safetensors` | `b462d8ce19844d834dc1d101a31433476817e54455fd45c685078eee5951b20e` |
| `inkling2_tiny.json` | `933857d64423600e4a40c2aeba229d3e5ed6af06afb84222c07bc1d81f093131` |
