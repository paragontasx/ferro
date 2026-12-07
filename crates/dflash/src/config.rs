//! The drafter's `config.json`: parsed, then admitted against a [`Pin`] (the published drafter's shape, which the
//! forward implements) and the target's [`TargetFacts`]. Anything else is refused by
//! the key's name; the caller exits 78.

use serde_json::{Map, Value};

use crate::Refusal;
use crate::target::{Softcap, SoftcapMode, TargetFacts};

/// The published drafter's fixed shape: everything the config states that the target does not decide.
#[derive(Clone, Debug, PartialEq)]
pub struct Pin {
    /// For messages: the drafter's name.
    pub name: &'static str,
    pub num_layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub sliding_window: usize,
    pub rope_theta: f64,
    pub rms_eps: f64,
    pub block_size: usize,
    pub conv_group: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
}

impl Pin {
    /// `incoai/Inkling-2-Mini-DFlash2` (notes §1).
    pub const INKLING2_MINI: Pin = Pin {
        name: "Inkling-2-Mini-DFlash2",
        num_layers: 5,
        heads: 32,
        kv_heads: 8,
        head_dim: 128,
        intermediate: 6912,
        sliding_window: 2048,
        rope_theta: 10000.0,
        rms_eps: 1e-6,
        block_size: 8,
        conv_group: 16,
        selector_rank: 256,
        selector_top_k: 16,
    };

    /// `RadixArk/Qwen4-35B-A3B-Dflash2` (`PLAN-qwen4-35b-a3b.md §1.1`).
    pub const QWEN4_35B_A3B: Pin = Pin {
        name: "Qwen4-35B-A3B-Dflash2",
        num_layers: 5,
        heads: 16,
        kv_heads: 2,
        head_dim: 128,
        intermediate: 6144,
        sliding_window: 2048,
        rope_theta: 10_000_000.0,
        rms_eps: 1e-6,
        block_size: 8,
        conv_group: 16,
        selector_rank: 256,
        selector_top_k: 16,
    };
    /// Published causality pin for known production drafters, or `None` for custom/toy pins.
    pub fn expected_causal(&self) -> Option<bool> {
        if self.name == Self::INKLING2_MINI.name {
            Some(false)
        } else if self.name == Self::QWEN4_35B_A3B.name {
            Some(true)
        } else {
            None
        }
    }
}
pub const CONV_TAPS: usize = 2;

/// An admitted config: the values the forward runs on.
#[derive(Clone, Debug, PartialEq)]
pub struct DrafterConfig {
    pub num_layers: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub intermediate: usize,
    pub rms_eps: f32,
    pub rope_theta: f64,
    pub sliding_window: usize,
    /// Rows of the codebooks (the target's vocabulary rows).
    pub vocab_size: usize,
    pub block_size: usize,
    pub conv_group: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub mask_id: u32,
    pub tap_ids: Vec<u32>,
    pub softcap: Option<Softcap>,
    /// Whether draft-block self-attention is causal (`true` for Qwen4-35B-A3B-Dflash2, `false` for Inkling 2 Mini).
    pub is_causal: bool,
    /// The target's valid vocabulary, carried for the readout.
    pub valid_vocab: usize,
}

impl DrafterConfig {
    /// Groups per convolution (Inkling 144).
    pub fn conv_groups(&self) -> usize {
        self.hidden / self.conv_group
    }

    /// Rows of each `kernel_projection` (2 sides × 2 taps × groups; Inkling 576).
    pub fn conv_projection_rows(&self) -> usize {
        2 * CONV_TAPS * self.conv_groups()
    }

    pub fn q_width(&self) -> usize {
        self.heads * self.head_dim
    }

    pub fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// The `fc` input width: taps × hidden.
    pub fn tap_row(&self) -> usize {
        self.tap_ids.len() * self.hidden
    }

    /// Committed positions a ring keeps: `sliding_window − 1` (notes §3.5).
    pub fn ring_rows(&self) -> usize {
        self.sliding_window - 1
    }
}

fn bad(key: &str, found: impl std::fmt::Display, want: impl std::fmt::Display) -> Refusal {
    Refusal::Config {
        key: key.to_string(),
        found: found.to_string(),
        want: want.to_string(),
    }
}

fn show(v: Option<&Value>) -> String {
    v.map_or_else(|| "absent".to_string(), |v| v.to_string())
}

fn uint(obj: &Map<String, Value>, key: &str, path: &str) -> Result<usize, Refusal> {
    obj.get(key)
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .ok_or_else(|| bad(path, show(obj.get(key)), "an unsigned integer"))
}

fn float(obj: &Map<String, Value>, key: &str, path: &str) -> Result<f64, Refusal> {
    obj.get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| bad(path, show(obj.get(key)), "a number"))
}

/// `key` absent or null, or equal to `ok`.
fn absent_or(obj: &Map<String, Value>, key: &str, path: &str, ok: &Value) -> Result<(), Refusal> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(()),
        Some(v) if v == ok => Ok(()),
        Some(v) => Err(bad(path, v, format!("absent or {ok}"))),
    }
}

fn absent_or_f64(obj: &Map<String, Value>, key: &str, path: &str, ok: f64) -> Result<(), Refusal> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(()),
        Some(v) if v.as_f64() == Some(ok) => Ok(()),
        Some(v) => Err(bad(path, v, format!("absent or {ok}"))),
    }
}

fn pinned(key: &str, found: usize, want: usize) -> Result<(), Refusal> {
    if found == want {
        Ok(())
    } else {
        Err(bad(key, found, want))
    }
}

/// The `dflash_config` keys the forward reads or checks. Any other key is refused: in that block a key changes what
/// the drafter computes.
const DFLASH_KEYS: &[&str] = &[
    "attention_mode",
    "attention_sink_bias",
    "attention_value_scale",
    "block_size",
    "conv_group_size",
    "conv_kernel_size",
    "final_logit_softcapping",
    "is_mla",
    "mask_token",
    "mask_token_id",
    "num_target_layers",
    "output_multiplier",
    "projector_type",
    "selector_rank",
    "selector_softcap_mode",
    "selector_top_k",
    "target_layer_ids",
];

/// Parse and admit `config.json` bytes for `pin` and `target`.
pub fn admit_config(
    bytes: &[u8],
    pin: &Pin,
    target: &TargetFacts,
) -> Result<DrafterConfig, Refusal> {
    let root: Value =
        serde_json::from_slice(bytes).map_err(|e| Refusal::ConfigJson(e.to_string()))?;
    let root = root
        .as_object()
        .ok_or_else(|| Refusal::ConfigJson("not a JSON object".into()))?;

    // What the drafter is.
    let arch = root.get("architectures");
    if arch != Some(&serde_json::json!(["DFlash2DraftModel"])) {
        return Err(bad("architectures", show(arch), "[\"DFlash2DraftModel\"]"));
    }
    let mt = root.get("model_type").and_then(Value::as_str);
    if mt != Some("qwen3") {
        return Err(bad("model_type", show(root.get("model_type")), "\"qwen3\""));
    }
    // `null` means the same as absent (HF/SpecForge writes it for unquantized checkpoints); the BF16
    // guarantee is also enforced per tensor by the manifest check.
    if root
        .get("quantization_config")
        .is_some_and(|v| !v.is_null())
    {
        return Err(bad(
            "quantization_config",
            show(root.get("quantization_config")),
            "absent or null: the BF16 originals are required",
        ));
    }

    // Root keys: causality is a config property (pinned per published model family).
    let is_causal = root
        .get("is_causal")
        .and_then(Value::as_bool)
        .ok_or_else(|| bad("is_causal", show(root.get("is_causal")), "a boolean"))?;
    if let Some(want) = pin.expected_causal()
        && is_causal != want
    {
        return Err(bad("is_causal", is_causal, want));
    }
    absent_or(
        root,
        "attention_bias",
        "attention_bias",
        &Value::Bool(false),
    )?;
    absent_or(
        root,
        "use_sliding_window",
        "use_sliding_window",
        &Value::Bool(true),
    )?;
    absent_or(
        root,
        "tie_word_embeddings",
        "tie_word_embeddings",
        &Value::Bool(false),
    )?;
    absent_or(
        root,
        "use_gemma_norm",
        "use_gemma_norm",
        &Value::Bool(false),
    )?;
    absent_or_f64(root, "partial_rotary_factor", "partial_rotary_factor", 1.0)?;
    match root.get("hidden_act").and_then(Value::as_str) {
        Some("silu") => {}
        _ => return Err(bad("hidden_act", show(root.get("hidden_act")), "\"silu\"")),
    }
    let rope_theta = match root.get("rope_parameters") {
        Some(Value::Object(rp)) => {
            match rp.get("rope_type").and_then(Value::as_str) {
                None | Some("default") => {}
                _ => {
                    return Err(bad(
                        "rope_parameters.rope_type",
                        show(rp.get("rope_type")),
                        "\"default\"",
                    ));
                }
            }
            absent_or_f64(
                rp,
                "partial_rotary_factor",
                "rope_parameters.partial_rotary_factor",
                1.0,
            )?;
            absent_or(
                rp,
                "use_fope",
                "rope_parameters.use_fope",
                &Value::Bool(false),
            )?;
            float(rp, "rope_theta", "rope_parameters.rope_theta")?
        }
        None | Some(Value::Null) => float(root, "rope_theta", "rope_theta")?,
        Some(v) => return Err(bad("rope_parameters", v, "an object")),
    };
    match root.get("rope_scaling") {
        None | Some(Value::Null) => {}
        Some(Value::Object(rs)) => {
            for k in rs.keys() {
                if !matches!(
                    k.as_str(),
                    "rope_type" | "type" | "rope_theta" | "partial_rotary_factor" | "use_fope"
                ) {
                    return Err(bad(
                        &format!("rope_scaling.{k}"),
                        show(rs.get(k)),
                        "absent (non-default rope_scaling is not implemented)",
                    ));
                }
            }
            for rk in ["rope_type", "type"] {
                match rs.get(rk) {
                    None | Some(Value::Null) => {}
                    Some(v) if v.as_str() == Some("default") => {}
                    Some(v) => return Err(bad(&format!("rope_scaling.{rk}"), v, "\"default\"")),
                }
            }
            absent_or_f64(
                rs,
                "partial_rotary_factor",
                "rope_scaling.partial_rotary_factor",
                1.0,
            )?;
            absent_or(rs, "use_fope", "rope_scaling.use_fope", &Value::Bool(false))?;
            if let Some(v) = rs.get("rope_theta")
                && !v.is_null()
            {
                let theta = float(rs, "rope_theta", "rope_scaling.rope_theta")?;
                if theta != rope_theta {
                    return Err(bad("rope_scaling.rope_theta", theta, rope_theta));
                }
            }
        }
        Some(v) => return Err(bad("rope_scaling", v, "null or a default-RoPE object")),
    }

    let num_layers = uint(root, "num_hidden_layers", "num_hidden_layers")?;
    let hidden = uint(root, "hidden_size", "hidden_size")?;
    let heads = uint(root, "num_attention_heads", "num_attention_heads")?;
    let kv_heads = uint(root, "num_key_value_heads", "num_key_value_heads")?;
    let head_dim = uint(root, "head_dim", "head_dim")?;
    let intermediate = uint(root, "intermediate_size", "intermediate_size")?;
    let rms_eps = float(root, "rms_norm_eps", "rms_norm_eps")?;
    let sliding_window = uint(root, "sliding_window", "sliding_window")?;
    let vocab_size = uint(root, "vocab_size", "vocab_size")?;

    match root.get("layer_types").and_then(Value::as_array) {
        Some(lt)
            if lt.len() == num_layers
                && lt.iter().all(|t| t.as_str() == Some("sliding_attention")) => {}
        _ => {
            return Err(bad(
                "layer_types",
                show(root.get("layer_types")),
                format!("{num_layers} × \"sliding_attention\""),
            ));
        }
    }

    // The dflash block.
    let df = root
        .get("dflash_config")
        .and_then(Value::as_object)
        .ok_or_else(|| {
            bad(
                "dflash_config",
                show(root.get("dflash_config")),
                "an object",
            )
        })?;
    if let Some(k) = df.keys().find(|k| !DFLASH_KEYS.contains(&k.as_str())) {
        return Err(bad(
            &format!("dflash_config.{k}"),
            show(df.get(k)),
            "absent (not implemented)",
        ));
    }
    let block_size = uint(df, "block_size", "dflash_config.block_size")?;
    let conv_kernel = uint(df, "conv_kernel_size", "dflash_config.conv_kernel_size")?;
    let conv_group = uint(df, "conv_group_size", "dflash_config.conv_group_size")?;
    let selector_rank = uint(df, "selector_rank", "dflash_config.selector_rank")?;
    let selector_top_k = uint(df, "selector_top_k", "dflash_config.selector_top_k")?;
    let mask_id = uint(df, "mask_token_id", "dflash_config.mask_token_id")?;
    absent_or_f64(
        df,
        "output_multiplier",
        "dflash_config.output_multiplier",
        1.0,
    )?;
    absent_or(
        df,
        "attention_value_scale",
        "dflash_config.attention_value_scale",
        &Value::Null,
    )?;
    absent_or(
        df,
        "attention_sink_bias",
        "dflash_config.attention_sink_bias",
        &Value::Bool(false),
    )?;
    absent_or(df, "is_mla", "dflash_config.is_mla", &Value::Bool(false))?;
    absent_or(
        df,
        "attention_mode",
        "dflash_config.attention_mode",
        &Value::String("gqa".to_string()),
    )?;
    absent_or(
        df,
        "projector_type",
        "dflash_config.projector_type",
        &Value::Null,
    )?;
    if let Some(v) = df.get("num_target_layers")
        && !v.is_null()
        && v.as_u64().is_none()
    {
        return Err(bad(
            "dflash_config.num_target_layers",
            v,
            "null or an unsigned integer",
        ));
    }
    if let Some(v) = df.get("mask_token")
        && !v.is_null()
        && v.as_str().is_none()
    {
        return Err(bad("dflash_config.mask_token", v, "null or a string"));
    }
    let tap_ids: Vec<u32> = match df.get("target_layer_ids").and_then(Value::as_array) {
        Some(a)
            if a.iter()
                .all(|v| v.as_u64().is_some_and(|x| x <= u64::from(u32::MAX))) =>
        {
            a.iter().map(|v| v.as_u64().unwrap_or(0) as u32).collect()
        }
        _ => {
            return Err(bad(
                "dflash_config.target_layer_ids",
                show(df.get("target_layer_ids")),
                "a list of unsigned integers",
            ));
        }
    };

    // The soft cap: value and mode, against the target's rule.
    let cap = match df.get("final_logit_softcapping") {
        None | Some(Value::Null) => None,
        Some(v) => match v.as_f64() {
            Some(c) if c > 0.0 => Some(c),
            Some(0.0) => None,
            _ => {
                return Err(bad(
                    "dflash_config.final_logit_softcapping",
                    v,
                    "a non-negative number",
                ));
            }
        },
    };
    let mode = match df.get("selector_softcap_mode") {
        None | Some(Value::Null) => None,
        Some(v) => Some(v.as_str().and_then(SoftcapMode::parse).ok_or_else(|| {
            bad(
                "dflash_config.selector_softcap_mode",
                v,
                "\"after_correction\" or \"before_correction\"",
            )
        })?),
    };
    let softcap = match (target.softcap, cap) {
        (None, None) => {
            if let Some(m) = mode {
                return Err(bad(
                    "dflash_config.selector_softcap_mode",
                    m.name(),
                    "absent: no soft cap",
                ));
            }
            None
        }
        (None, Some(c)) => {
            return Err(bad(
                "dflash_config.final_logit_softcapping",
                c,
                "absent for this target",
            ));
        }
        (Some(t), None) => {
            return Err(bad(
                "dflash_config.final_logit_softcapping",
                "absent",
                t.cap,
            ));
        }
        (Some(t), Some(c)) => {
            if c != f64::from(t.cap) {
                return Err(bad("dflash_config.final_logit_softcapping", c, t.cap));
            }
            // SGLang's default is before_correction (the drafter repo's patch, P:97); this target needs its mode
            // stated.
            let found = mode.map_or("absent", SoftcapMode::name);
            if mode != Some(t.mode) {
                return Err(bad(
                    "dflash_config.selector_softcap_mode",
                    found,
                    t.mode.name(),
                ));
            }
            Some(t)
        }
    };

    // Forward-shape consistency.
    if heads == 0 || kv_heads == 0 || heads % kv_heads != 0 {
        return Err(bad(
            "num_key_value_heads",
            kv_heads,
            format!("a divisor of num_attention_heads {heads}"),
        ));
    }
    if head_dim % 2 != 0 {
        return Err(bad("head_dim", head_dim, "even (RoPE pairs)"));
    }
    if conv_group == 0 || hidden % conv_group != 0 {
        return Err(bad(
            "dflash_config.conv_group_size",
            conv_group,
            format!("a divisor of hidden_size {hidden}"),
        ));
    }
    pinned("dflash_config.conv_kernel_size", conv_kernel, CONV_TAPS)?;
    if sliding_window < 2 {
        return Err(bad("sliding_window", sliding_window, "at least 2"));
    }

    // The published drafter's shape.
    pinned("num_hidden_layers", num_layers, pin.num_layers)?;
    pinned("num_attention_heads", heads, pin.heads)?;
    pinned("num_key_value_heads", kv_heads, pin.kv_heads)?;
    pinned("head_dim", head_dim, pin.head_dim)?;
    pinned("intermediate_size", intermediate, pin.intermediate)?;
    pinned("sliding_window", sliding_window, pin.sliding_window)?;
    pinned("dflash_config.block_size", block_size, pin.block_size)?;
    pinned("dflash_config.conv_group_size", conv_group, pin.conv_group)?;
    pinned(
        "dflash_config.selector_rank",
        selector_rank,
        pin.selector_rank,
    )?;
    pinned(
        "dflash_config.selector_top_k",
        selector_top_k,
        pin.selector_top_k,
    )?;
    if rope_theta != pin.rope_theta {
        return Err(bad("rope_theta", rope_theta, pin.rope_theta));
    }
    if rms_eps != pin.rms_eps {
        return Err(bad("rms_norm_eps", rms_eps, pin.rms_eps));
    }

    // The fit to the target.
    pinned("hidden_size", hidden, target.hidden)?;
    if target.tap_width != target.hidden {
        return Err(bad("target tap width", target.tap_width, target.hidden));
    }
    pinned("vocab_size", vocab_size, target.vocab_rows)?;
    if tap_ids != target.tap_ids {
        return Err(bad(
            "dflash_config.target_layer_ids",
            format!("{tap_ids:?}"),
            format!("{:?}", target.tap_ids),
        ));
    }
    if mask_id != target.mask_id as usize || mask_id >= target.valid_vocab {
        return Err(bad(
            "dflash_config.mask_token_id",
            mask_id,
            format!(
                "{} (below the valid vocabulary {})",
                target.mask_id, target.valid_vocab
            ),
        ));
    }
    if target.valid_vocab > vocab_size {
        return Err(bad(
            "target valid vocabulary",
            target.valid_vocab,
            format!("at most vocab_size {vocab_size}"),
        ));
    }
    if selector_top_k == 0 || selector_top_k > target.valid_vocab {
        return Err(bad(
            "dflash_config.selector_top_k",
            selector_top_k,
            format!("1..={}", target.valid_vocab),
        ));
    }

    Ok(DrafterConfig {
        num_layers,
        hidden,
        heads,
        kv_heads,
        head_dim,
        intermediate,
        rms_eps: rms_eps as f32,
        rope_theta,
        sliding_window,
        vocab_size,
        block_size,
        conv_group,
        selector_rank,
        selector_top_k,
        mask_id: mask_id as u32,
        tap_ids,
        softcap,
        is_causal,
        valid_vocab: target.valid_vocab,
    })
}
