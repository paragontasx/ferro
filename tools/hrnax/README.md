# `tools/hrnax/` — Offline PTQ, KL Evaluator & Direct-STE QAD Toolkit for `hrnax-v1`

From-scratch Python offline PTQ & Direct-STE QAD toolkit for `hivengine` (Inkling 2 Mini HR-NAX). All core rotation (`H_128 -> P -> H_128`),
deterministic `SplitMix64` sign generation, mid-riser quantization, and sub-byte `int4b` packing
are cross-verified byte-for-byte against the Rust CPU oracle in `crates/hrnax-ref`.

## Backends
- **Pure Python stdlib** (`rotation.py`, `quant.py` `*_py` functions): zero dependencies, runs
  cross-language golden vector parity tests under bare `/usr/bin/python3`.
- **NumPy + `safetensors`** (`--backend numpy`): full end-to-end streaming calibration, GPTQ
  quantization, sharded `.safetensors` pack writing, manifest verification, and KL evaluation on CPU.
- **PyTorch CPU/CUDA** (`--backend auto` / `--backend torch`): GPU-resident `FastInkling2GPU`
  forward (`~18.3 GB` native / `~14.4 GB` HR-NAX), bit-exact batched-32 GPU FP64 GPTQ
  (`quantize_experts_batch_torch`), and Direct-STE Scale + LoRA QAD (`qad.py`, peak VRAM `<= 40 GB`
  on A100-SXM4-80GB).

## CLI examples

Inspect exact Inkling 2 Mini resident-byte budgets:
```bash
python3 -m tools.hrnax.cli inspect-budget
python3 -m tools.hrnax.cli inspect-budget --t8-layers 20,21,22,23
python3 -m tools.hrnax.cli inspect-budget --int8-embed
```

Quantize a native Inkling 2 Mini checkpoint (Candidate A: per-row `s[n]`, `T8` attn/head + `T4` experts;
`--backend auto` automatically uses PyTorch CUDA when available):
```bash
python3 -m tools.hrnax.cli quantize \
  --src /path/to/Inkling-2-Mini \
  --dst /path/to/Inkling-2-Mini-hrnax-v1 \
  --calib-tokens /path/to/calib_512.jsonl \
  --calib-seqs 512 --seq-len 512 --batch-seqs 128
```

Optional ablations:
- Candidate B (promote native MXFP8 expert layers `20..23` to `T8`): add `--t8-layers 20,21,22,23`
- Block-128 A/B comparison: add `--block-size 128`
- Non-rotated block-128 INT8 embedding (`HR-O8`): add `--int8-embed`
- Pure-sign ablation (no SmoothQuant magnitude scaling): add `--smooth-alpha 0.0`

Evaluate per-expert routed-token error and sealed whole-model KL (with exact `F16` post-`rms_hfull` activations, constant ~72 KB streaming RAM, and optional teacher top-64 cache export for `H2` reuse):
```bash
python3 -m tools.hrnax.cli eval-kl \
  --src /path/to/Inkling-2-Mini \
  --pack /path/to/Inkling-2-Mini-hrnax-v1 \
  --eval-tokens /path/to/sealed_256.jsonl \
  --eval-seqs 256 --seq-len 512 --batch-seqs 128 \
  --save-teacher-top64 /path/to/sealed_256_teacher_top64.npz
```

Prepare real Inkling 2 tokenized calibration and strictly disjoint sealed-eval sets (public HF datasets always fetched with `token=False`):
```bash
python3 -m tools.hrnax.prep_tokens \
  --model-dir /path/to/Inkling-2-Mini \
  --calib-out calib_512.jsonl \
  --eval-out sealed_256.jsonl \
  --calib-seqs 512 --eval-seqs 256 --seq-len 512
```

Turnkey Google Colab notebooks:
- H1.4 PTQ: `tools/hrnax/notebooks/hrnax_H1_4_ptq_colab.ipynb`
- H2 Direct-STE QAD: `tools/hrnax/notebooks/hrnax_H2_qad_colab.ipynb`

### Milestone H2 — Direct-STE Scale + LoRA QAD (Zero Bake-In Loss)
```bash
# 0. Build 6-domain QAD training set (strictly disjoint from sealed_256, calib_512, and ei-v1):
python3 -m tools.hrnax.cli prep-qad-data \
  --model-dir /path/to/Inkling-2-Mini \
  --exclude-jsonl /path/to/sealed_256.jsonl \
  --exclude-jsonl /path/to/calib_512.jsonl \
  --exclude-jsonl fixtures/prompts/ei-v1.json \
  --out qad_train_2048.jsonl --num-seqs 2048 --seq-len 1024 --min-tokens 512

# 1. Stage 1 — Cache offline top-64 teacher logits (resumable shards):
python3 -m tools.hrnax.cli cache-teacher \
  --src /path/to/Inkling-2-Mini --tokens qad_train_2048.jsonl \
  --out teacher_top64_2048/ --batch-seqs 32 --kl-chunk-tokens 256 --device cuda

# 2. Stage 2 — Direct-STE Scale + LoRA QAD (<= 40 GB VRAM on A100-80GB):
python3 -m tools.hrnax.cli train-qad \
  --base-pack /path/to/inkling2-hrnax-candA \
  --teacher-cache teacher_top64_2048/ \
  --eval-teacher-cache /path/to/sealed_256_teacher_top64.npz \
  --out-dir qad_ckpts/ --auto-resume --device cuda

# 3. Stage 3 — Bit-exact export (13.984 GiB, zero runtime LoRA, 0.0 bake-in loss):
python3 -m tools.hrnax.cli export-qad \
  --base-pack /path/to/inkling2-hrnax-candA \
  --checkpoint qad_ckpts/best_trainable_state.pt \
  --dst /path/to/inkling2-hrnax-candA-qad \
  --sealed-eval-npz /path/to/sealed_256_teacher_top64.npz --device cuda
```

Verify pack integrity and manifest completeness:
```bash
python3 -m tools.hrnax.cli verify-pack --pack /path/to/Inkling-2-Mini-hrnax-v1
```

## Tests
```bash
python3 -m unittest discover -s tools/hrnax/tests -v
```
