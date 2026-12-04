//! The tiny drafter: the real drafter's structure at toy widths (hidden 64, 2 layers, 4 query / 2 KV heads × 16,
//! MLP 96, 4 conv groups, rank 8, top 4) and the real window (2048), block (8) and RoPE θ. Weights are seeded
//! random BF16. It runs through the same admission as the real one, on disk or in memory.

use std::path::Path;

use serde_json::json;

use super::Rng;
use crate::config::{DrafterConfig, Pin, admit_config};
use crate::manifest::{Role, expected};
use crate::target::{DraftTarget, Embedding, Softcap, SoftcapMode, TargetFacts};
use crate::twin::TwinDrafter;
use crate::twin::math::rms;
use crate::twin::weights::{Weights, bf16_to_f32};

pub const TINY_PIN: Pin = Pin {
    name: "tiny-dflash2",
    num_layers: 2,
    heads: 4,
    kv_heads: 2,
    head_dim: 16,
    intermediate: 96,
    sliding_window: 2048,
    rope_theta: 10000.0,
    rms_eps: 1e-6,
    block_size: 8,
    conv_group: 16,
    selector_rank: 8,
    selector_top_k: 4,
};

pub const TINY_HIDDEN: usize = 64;
pub const TINY_VOCAB_ROWS: usize = 320;
pub const TINY_VALID: usize = 300;
pub const TINY_MASK: u32 = 298;

/// Inkling-shaped: 4 taps ending at the final-norm id, normed embedding, cap 30 after the correction.
pub fn inkling_like_facts() -> TargetFacts {
    TargetFacts {
        tap_ids: vec![1, 3, 5, 6],
        tap_width: TINY_HIDDEN,
        hidden: TINY_HIDDEN,
        vocab_rows: TINY_VOCAB_ROWS,
        valid_vocab: TINY_VALID,
        mask_id: TINY_MASK,
        softcap: Some(Softcap {
            cap: 30.0,
            mode: SoftcapMode::AfterCorrection,
        }),
        embedding: Embedding::Normed,
    }
}

/// Generic uncapped target: 5 taps, raw embedding, no cap, the whole vocabulary valid.
pub fn raw_uncapped_facts() -> TargetFacts {
    TargetFacts {
        tap_ids: vec![0, 1, 2, 3, 4],
        tap_width: TINY_HIDDEN,
        hidden: TINY_HIDDEN,
        vocab_rows: TINY_VOCAB_ROWS,
        valid_vocab: TINY_VOCAB_ROWS,
        mask_id: TINY_MASK,
        softcap: None,
        embedding: Embedding::Raw,
    }
}

/// The real target's facts as plan §9.1 and the notes state them (T13's `DraftTarget` impl must state the same).
pub fn inkling2_mini_facts() -> TargetFacts {
    TargetFacts {
        tap_ids: vec![5, 23, 41, 48],
        tap_width: 2304,
        hidden: 2304,
        vocab_rows: 201_024,
        valid_vocab: 200_058,
        mask_id: 200_056,
        softcap: Some(Softcap {
            cap: 30.0,
            mode: SoftcapMode::AfterCorrection,
        }),
        embedding: Embedding::Normed,
    }
}

/// Verified `Qwen/Qwen4-35B-A3B` target facts for `RadixArk/Qwen4-35B-A3B-Dflash2`.
pub fn qwen4_35b_a3b_facts() -> TargetFacts {
    TargetFacts {
        tap_ids: vec![19, 23, 27, 31, 35],
        tap_width: 2048,
        hidden: 2048,
        vocab_rows: 248_320,
        valid_vocab: 248_320,
        mask_id: 248_077,
        softcap: None,
        embedding: Embedding::Raw,
    }
}

/// A `config.json` in the published file's layout for `pin` and `facts`.
pub fn config_json(pin: &Pin, facts: &TargetFacts) -> serde_json::Value {
    let mut df = json!({
        "block_size": pin.block_size,
        "conv_group_size": pin.conv_group,
        "conv_kernel_size": 2,
        "mask_token_id": facts.mask_id,
        "selector_rank": pin.selector_rank,
        "selector_top_k": pin.selector_top_k,
        "target_layer_ids": facts.tap_ids,
    });
    if let Some(c) = facts.softcap {
        df["final_logit_softcapping"] = json!(c.cap);
        df["selector_softcap_mode"] = json!(c.mode.name());
    }
    json!({
        "architectures": ["DFlash2DraftModel"],
        "attention_bias": false,
        "attention_dropout": 0.0,
        "dflash_config": df,
        "dtype": "bfloat16",
        "head_dim": pin.head_dim,
        "hidden_act": "silu",
        "hidden_size": facts.hidden,
        "intermediate_size": pin.intermediate,
        "is_causal": false,
        "layer_types": vec!["sliding_attention"; pin.num_layers],
        "max_position_embeddings": 1_048_576,
        "model_type": "qwen3",
        "num_attention_heads": pin.heads,
        "num_hidden_layers": pin.num_layers,
        "num_key_value_heads": pin.kv_heads,
        "rms_norm_eps": pin.rms_eps,
        "rope_parameters": {"rope_theta": pin.rope_theta, "rope_type": "default"},
        "sliding_window": pin.sliding_window,
        "tie_word_embeddings": false,
        "use_cache": false,
        "use_sliding_window": true,
        "vocab_size": facts.vocab_rows,
    })
}

/// The admitted config of the tiny drafter for `facts`.
pub fn tiny_config(facts: &TargetFacts) -> DrafterConfig {
    let bytes = serde_json::to_vec(&config_json(&TINY_PIN, facts)).expect("json");
    admit_config(&bytes, &TINY_PIN, facts).expect("the tiny config is admitted")
}

/// Seeded random BF16 tensors for `cfg`, in name order: `(name, shape, bits)`. Matrices `N(0, 1/√in)`; norms
/// `1 + 0.1·N`; conv bases tap 0 `1 + 0.1·N`, tap 1 `0.2·N`; codebooks `N(0, 0.5)`.
pub fn random_tensors(cfg: &DrafterConfig, seed: u64) -> Vec<(String, Vec<u64>, Vec<u16>)> {
    let mut rng = Rng::new(seed);
    expected(cfg)
        .into_iter()
        .map(|e| {
            let n: u64 = e.shape.iter().product();
            let bits = match e.role {
                Role::Norm => (0..n).map(|_| rng.bf16(1.0, 0.1)).collect(),
                Role::Codebook => (0..n).map(|_| rng.bf16(0.0, 0.5)).collect(),
                Role::Fc | Role::Matrix => {
                    let sd = 1.0 / (e.shape[1] as f64).sqrt();
                    (0..n).map(|_| rng.bf16(0.0, sd)).collect()
                }
                Role::ConvBase => {
                    let h = e.shape[2];
                    (0..n)
                        .map(|i| {
                            if (i / h) % 2 == 0 {
                                rng.bf16(1.0, 0.1)
                            } else {
                                rng.bf16(0.0, 0.2)
                            }
                        })
                        .collect()
                }
            };
            (e.name, e.shape, bits)
        })
        .collect()
}

/// Write `<dir>/config.json` and `<dir>/model.safetensors` (header padded to 8 bytes, tensors in the given order).
pub fn write_drafter(
    dir: &Path,
    config: &serde_json::Value,
    tensors: &[(String, Vec<u64>, Vec<u16>)],
    dtype: &str,
) {
    std::fs::create_dir_all(dir).expect("mkdir");
    std::fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(config).expect("json"),
    )
    .expect("write");
    let mut header = serde_json::Map::new();
    let mut off = 0u64;
    for (name, shape, bits) in tensors {
        let len = 2 * bits.len() as u64;
        header.insert(
            name.clone(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [off, off + len]}),
        );
        off += len;
    }
    let mut h = serde_json::to_vec(&serde_json::Value::Object(header)).expect("json");
    while !h.len().is_multiple_of(8) {
        h.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + h.len() + off as usize);
    out.extend_from_slice(&(h.len() as u64).to_le_bytes());
    out.extend_from_slice(&h);
    for (_, _, bits) in tensors {
        for b in bits {
            out.extend_from_slice(&b.to_le_bytes());
        }
    }
    std::fs::write(dir.join("model.safetensors"), out).expect("write");
}

/// A tiny target: a random embedding table, an RMS `embed_norm` when the facts say normed, and a random head.
#[derive(Clone, Debug)]
pub struct TinyTarget {
    pub facts: TargetFacts,
    /// `[vocab_rows][hidden]`.
    pub embed: Vec<f32>,
    pub embed_norm: Vec<f32>,
    /// `[vocab_rows][hidden]`.
    pub head: Vec<f32>,
}

impl TinyTarget {
    pub fn new(facts: TargetFacts, seed: u64) -> TinyTarget {
        let mut rng = Rng::new(seed ^ 0x007A_26E7);
        let n = facts.vocab_rows * facts.hidden;
        let embed = (0..n).map(|_| bf16_to_f32(rng.bf16(0.0, 1.0))).collect();
        let embed_norm = (0..facts.hidden)
            .map(|_| bf16_to_f32(rng.bf16(1.0, 0.1)))
            .collect();
        // A head scaled so logits spread over a few units: with cap 30 the cap bends the top but keeps the order.
        let sd = 4.0 / (facts.hidden as f64).sqrt();
        let head = (0..n).map(|_| bf16_to_f32(rng.bf16(0.0, sd))).collect();
        TinyTarget {
            facts,
            embed,
            embed_norm,
            head,
        }
    }

    /// Taps of one token: seeded random BF16 values, `[taps × hidden]`.
    pub fn taps(&self, seed: u64) -> Vec<f32> {
        let mut rng = Rng::new(seed.wrapping_mul(0x9E37_79B9).wrapping_add(17));
        (0..self.facts.tap_row())
            .map(|_| bf16_to_f32(rng.bf16(0.0, 1.0)))
            .collect()
    }
}

impl DraftTarget for TinyTarget {
    fn facts(&self) -> &TargetFacts {
        &self.facts
    }

    fn embed(&self, ids: &[u32]) -> Vec<f32> {
        let h = self.facts.hidden;
        let rows = ops::cpu::gather_rows(&self.embed, h, ids, 1);
        match self.facts.embedding {
            Embedding::Raw => rows,
            Embedding::Normed => rms(&rows, h, &self.embed_norm, 1e-6),
        }
    }

    fn head_logits(&self, rows: &[f32], n: usize) -> Vec<f32> {
        let (h, v) = (self.facts.hidden, self.facts.valid_vocab);
        ops::cpu::matmul(&self.head[..v * h], 1, v, h, rows, n, gpu_rt::Elem::F32)
    }
}

/// A tiny twin drafter and its target, both from `seed`.
pub fn tiny_twin(facts: TargetFacts, seed: u64) -> (TwinDrafter, TinyTarget) {
    let cfg = tiny_config(&facts);
    let tensors = random_tensors(&cfg, seed);
    let w = Weights::from_bits(&cfg, |name| {
        tensors
            .iter()
            .find(|t| t.0 == name)
            .unwrap_or_else(|| panic!("{name}"))
            .2
            .clone()
    });
    (TwinDrafter::new(cfg, w), TinyTarget::new(facts, seed))
}
