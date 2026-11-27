//! The drafter's weights on the host for the twin: matrices and norms as exact `f32` values of their BF16 bytes; the
//! two codebooks kept as BF16 bits (on the real drafter they are 2 × 103 M values).

use crate::config::DrafterConfig;
use crate::load::Loaded;

/// One layer's tensors (names in `manifest::LAYER_TENSORS`).
#[derive(Clone, Debug)]
pub struct LayerWeights {
    pub input_norm: Vec<f32>,
    pub post_norm: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub o: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
    pub attn_conv_base: Vec<f32>,
    pub attn_conv_proj: Vec<f32>,
    pub mlp_conv_base: Vec<f32>,
    pub mlp_conv_proj: Vec<f32>,
}

/// All the drafter's tensors.
#[derive(Clone, Debug)]
pub struct Weights {
    pub fc: Vec<f32>,
    pub hidden_norm: Vec<f32>,
    pub norm: Vec<f32>,
    pub layers: Vec<LayerWeights>,
    pub hidden_projection: Vec<f32>,
    /// `[vocab][rank]` BF16 bits.
    pub predecessor: Vec<u16>,
    pub successor: Vec<u16>,
    pub rank: usize,
}

impl Weights {
    /// Build from a source of BF16 bits by tensor name.
    pub fn from_bits(cfg: &DrafterConfig, mut get: impl FnMut(&str) -> Vec<u16>) -> Weights {
        let mut f = |name: &str| -> Vec<f32> { get(name).into_iter().map(bf16_to_f32).collect() };
        let layers = (0..cfg.num_layers)
            .map(|l| {
                let mut t = |n: &str| f(&format!("layers.{l}.{n}"));
                LayerWeights {
                    input_norm: t("input_layernorm.weight"),
                    post_norm: t("post_attention_layernorm.weight"),
                    q: t("self_attn.q_proj.weight"),
                    k: t("self_attn.k_proj.weight"),
                    v: t("self_attn.v_proj.weight"),
                    o: t("self_attn.o_proj.weight"),
                    q_norm: t("self_attn.q_norm.weight"),
                    k_norm: t("self_attn.k_norm.weight"),
                    gate: t("mlp.gate_proj.weight"),
                    up: t("mlp.up_proj.weight"),
                    down: t("mlp.down_proj.weight"),
                    attn_conv_base: t("attention_conv.base_kernel"),
                    attn_conv_proj: t("attention_conv.kernel_projection.weight"),
                    mlp_conv_base: t("mlp_conv.base_kernel"),
                    mlp_conv_proj: t("mlp_conv.kernel_projection.weight"),
                }
            })
            .collect();
        let fc = f("fc.weight");
        let hidden_norm = f("hidden_norm.weight");
        let norm = f("norm.weight");
        let hidden_projection = f("candidate_selector.hidden_projection.weight");
        Weights {
            fc,
            hidden_norm,
            norm,
            layers,
            hidden_projection,
            predecessor: get("candidate_selector.predecessor_codebook"),
            successor: get("candidate_selector.successor_codebook"),
            rank: cfg.selector_rank,
        }
    }

    /// From an admitted drafter on disk.
    pub fn from_loaded(l: &Loaded) -> Weights {
        Weights::from_bits(&l.config, |name| {
            l.bf16(name)
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes(*c))
                .collect()
        })
    }

    /// Row `id` of the predecessor codebook as `f32`.
    pub fn pred_row(&self, id: u32) -> Vec<f32> {
        codebook_row(&self.predecessor, self.rank, id)
    }

    /// Row `id` of the successor codebook as `f32`.
    pub fn succ_row(&self, id: u32) -> Vec<f32> {
        codebook_row(&self.successor, self.rank, id)
    }
}

fn codebook_row(cb: &[u16], rank: usize, id: u32) -> Vec<f32> {
    let i = id as usize * rank;
    cb[i..i + rank].iter().map(|&b| bf16_to_f32(b)).collect()
}

/// The exact `f32` value of BF16 bits.
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}
