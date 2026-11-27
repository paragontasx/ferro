//! The drafter's tensors: every name and shape the config implies (notes §2; 81 for Inkling), all BF16. A header is
//! admitted only when it holds exactly these: a tensor missing, extra, of another shape or another dtype is refused
//! by name. Every tensor is classified; there is no "unknown".

use std::collections::BTreeMap;

use crate::Refusal;
use crate::config::{CONV_TAPS, DrafterConfig};

/// What a tensor is, for the loader and for `admit`'s listing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// `fc.weight`: taps → hidden.
    Fc,
    /// A norm weight: `hidden_norm`, `norm`, a layer's two norms, `q_norm`, `k_norm`.
    Norm,
    /// A plain `[out][in]` matrix of a layer or of the selector.
    Matrix,
    /// `base_kernel` `[2 sides][2 taps][hidden]`.
    ConvBase,
    /// A selector codebook `[vocab][rank]`.
    Codebook,
}

/// One expected tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Expected {
    pub name: String,
    pub shape: Vec<u64>,
    pub role: Role,
}

/// Per-layer tensor names, without the `layers.<l>.` prefix, in the header's sorted order.
pub const LAYER_TENSORS: [&str; 15] = [
    "attention_conv.base_kernel",
    "attention_conv.kernel_projection.weight",
    "input_layernorm.weight",
    "mlp.down_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp_conv.base_kernel",
    "mlp_conv.kernel_projection.weight",
    "post_attention_layernorm.weight",
    "self_attn.k_norm.weight",
    "self_attn.k_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_norm.weight",
    "self_attn.q_proj.weight",
    "self_attn.v_proj.weight",
];

/// Every tensor `cfg` implies, sorted by name.
pub fn expected(cfg: &DrafterConfig) -> Vec<Expected> {
    let h = cfg.hidden as u64;
    let q = cfg.q_width() as u64;
    let kv = cfg.kv_width() as u64;
    let hd = cfg.head_dim as u64;
    let mlp = cfg.intermediate as u64;
    let conv = cfg.conv_projection_rows() as u64;
    let rank = cfg.selector_rank as u64;
    let vocab = cfg.vocab_size as u64;
    let taps = CONV_TAPS as u64;
    let mut v = vec![
        (
            "fc.weight".to_string(),
            vec![h, cfg.tap_row() as u64],
            Role::Fc,
        ),
        ("hidden_norm.weight".to_string(), vec![h], Role::Norm),
        ("norm.weight".to_string(), vec![h], Role::Norm),
        (
            "candidate_selector.hidden_projection.weight".to_string(),
            vec![rank, h],
            Role::Matrix,
        ),
        (
            "candidate_selector.predecessor_codebook".to_string(),
            vec![vocab, rank],
            Role::Codebook,
        ),
        (
            "candidate_selector.successor_codebook".to_string(),
            vec![vocab, rank],
            Role::Codebook,
        ),
    ];
    for l in 0..cfg.num_layers {
        for t in LAYER_TENSORS {
            let (shape, role) = match t {
                "attention_conv.base_kernel" | "mlp_conv.base_kernel" => {
                    (vec![2, taps, h], Role::ConvBase)
                }
                "attention_conv.kernel_projection.weight" | "mlp_conv.kernel_projection.weight" => {
                    (vec![conv, h], Role::Matrix)
                }
                "input_layernorm.weight" | "post_attention_layernorm.weight" => {
                    (vec![h], Role::Norm)
                }
                "self_attn.q_norm.weight" | "self_attn.k_norm.weight" => (vec![hd], Role::Norm),
                "mlp.down_proj.weight" => (vec![h, mlp], Role::Matrix),
                "mlp.gate_proj.weight" | "mlp.up_proj.weight" => (vec![mlp, h], Role::Matrix),
                "self_attn.q_proj.weight" => (vec![q, h], Role::Matrix),
                "self_attn.k_proj.weight" | "self_attn.v_proj.weight" => {
                    (vec![kv, h], Role::Matrix)
                }
                "self_attn.o_proj.weight" => (vec![h, q], Role::Matrix),
                _ => unreachable!("LAYER_TENSORS lists only these"),
            };
            v.push((format!("layers.{l}.{t}"), shape, role));
        }
    }
    let mut out: Vec<Expected> = v
        .into_iter()
        .map(|(name, shape, role)| Expected { name, shape, role })
        .collect();
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

/// One tensor as a header states it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Found<'a> {
    pub name: &'a str,
    pub dtype: &'a str,
    pub shape: &'a [u64],
}

/// The admitted manifest: each tensor with its role, in name order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Manifest {
    pub tensors: Vec<Expected>,
    /// Sum of the tensors' bytes (BF16).
    pub bytes: u64,
}

/// Check a header against `cfg`. Refusals name the tensor: the first missing (in name order), else the first extra,
/// else the first of a wrong dtype or shape.
pub fn admit_tensors(cfg: &DrafterConfig, found: &[Found<'_>]) -> Result<Manifest, Refusal> {
    let want = expected(cfg);
    let mut have: BTreeMap<&str, &Found<'_>> = BTreeMap::new();
    for f in found {
        if have.insert(f.name, f).is_some() {
            return Err(Refusal::Tensor {
                name: f.name.to_string(),
                why: "named twice".into(),
            });
        }
    }
    let wanted: BTreeMap<&str, &Expected> = want.iter().map(|e| (e.name.as_str(), e)).collect();
    if let Some(e) = want.iter().find(|e| !have.contains_key(e.name.as_str())) {
        return Err(Refusal::Tensor {
            name: e.name.clone(),
            why: "missing".into(),
        });
    }
    if let Some(n) = have.keys().find(|n| !wanted.contains_key(*n)) {
        return Err(Refusal::Tensor {
            name: (*n).to_string(),
            why: "not a tensor of this drafter".into(),
        });
    }
    let mut bytes = 0u64;
    for e in &want {
        let f = have[e.name.as_str()];
        if f.dtype != "BF16" {
            return Err(Refusal::Tensor {
                name: e.name.clone(),
                why: format!("is {}, the BF16 originals are required", f.dtype),
            });
        }
        if f.shape != e.shape.as_slice() {
            return Err(Refusal::Tensor {
                name: e.name.clone(),
                why: format!("shape {:?}, want {:?}", f.shape, e.shape),
            });
        }
        bytes += 2 * e.shape.iter().product::<u64>();
    }
    Ok(Manifest {
        tensors: want,
        bytes,
    })
}
