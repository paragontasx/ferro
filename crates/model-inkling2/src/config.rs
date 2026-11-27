//! The Inkling 2 Mini `config.json`: `text_config`, `vision_config` and `loop_config` are
//! read; `mtp_config` is read and ignored (the built-in draft head is never loaded).
//!
//! Two steps, so that toy packs with other sizes can share the parser:
//! - [`Config::parse`] reads every field into [`Config`] and checks only what makes the geometry computable
//!   (non-zero sizes, heads that divide, a loop inside the layers). Toy packs and random-weight fixtures use it.
//! - [`Config::from_json`] is `parse` plus [`check_pinned`]: every value of [`PINNED`] must be exactly the
//!   published pack's. Anything else is refused by field name (exit 78 at boot).
//!
//! Unknown keys inside `text_config`, `vision_config` and `loop_config` are refused by name too; at the root only
//! [`ROOT_IGNORED`] may appear beside the known keys.

use serde_json::{Map, Value};

/// Why `config.json` is not admitted. Every variant names the field (dotted path from the root).
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ConfigError {
    #[error("config.json: not a JSON object: {0}")]
    Json(String),
    #[error("config.json: `{0}` is missing")]
    Missing(String),
    #[error("config.json: `{field}` is malformed (want {want})")]
    Malformed { field: String, want: &'static str },
    #[error("config.json: `{field}` = {got} is refused: this engine admits {want} only")]
    Refused {
        field: String,
        got: String,
        want: String,
    },
    #[error("config.json: unknown key `{0}`")]
    UnknownKey(String),
    #[error("config.json: `{field}`: {why}")]
    Geometry { field: String, why: String },
}

impl ConfigError {
    /// The dotted field path the error names (`""` for [`ConfigError::Json`]).
    pub fn field(&self) -> &str {
        match self {
            ConfigError::Json(_) => "",
            ConfigError::Missing(f) | ConfigError::UnknownKey(f) => f,
            ConfigError::Malformed { field, .. }
            | ConfigError::Refused { field, .. }
            | ConfigError::Geometry { field, .. } => field,
        }
    }
}

type R<T> = Result<T, ConfigError>;

/// One pinned value of §3.2.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pin {
    U(u64),
    /// Compared after rounding both sides to f32 (the forward computes in f32).
    F(f64),
    B(bool),
    S(&'static str),
    List(&'static [u64]),
}

impl Pin {
    fn want(&self) -> String {
        match self {
            Pin::U(v) => v.to_string(),
            Pin::F(v) => v.to_string(),
            Pin::B(v) => v.to_string(),
            Pin::S(v) => format!("\"{v}\""),
            Pin::List(v) => format!("{v:?}"),
        }
    }
}

/// The published pack's sliding-window layers (all but 5, 11, 17, 23).
pub const LOCAL_LAYER_IDS: &[u64] = &[
    0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22,
];

/// Every value [`Config::from_json`] admits, by dotted path.
pub const PINNED: &[(&str, Pin)] = &[
    ("model_type", Pin::S(crate::MODEL_TYPE)),
    ("eos_token_id", Pin::U(200_006)),
    ("quantization_config.quant_method", Pin::S("hrnax")),
    // text
    ("text_config.model_type", Pin::S("inkling2_loop_text")),
    ("text_config.torch_dtype", Pin::S("bfloat16")),
    ("text_config.hidden_size", Pin::U(2304)),
    ("text_config.num_hidden_layers", Pin::U(24)),
    ("text_config.vocab_size", Pin::U(201_024)),
    ("text_config.unpadded_vocab_size", Pin::U(200_058)),
    ("text_config.num_attention_heads", Pin::U(24)),
    ("text_config.num_key_value_heads", Pin::U(8)),
    ("text_config.head_dim", Pin::U(128)),
    ("text_config.swa_head_dim", Pin::U(128)),
    ("text_config.swa_num_attention_heads", Pin::U(24)),
    ("text_config.swa_num_key_value_heads", Pin::U(8)),
    ("text_config.d_rel", Pin::U(16)),
    ("text_config.rel_extent", Pin::U(1024)),
    ("text_config.q_bias", Pin::B(false)),
    ("text_config.o_bias", Pin::B(false)),
    ("text_config.log_scaling_n_floor", Pin::U(8192)),
    ("text_config.log_scaling_alpha", Pin::F(0.1)),
    ("text_config.rms_norm_eps", Pin::F(1e-6)),
    ("text_config.use_value_norm_no_gamma", Pin::B(true)),
    (
        "text_config.qk_l2_clip_threshold",
        Pin::F(22.627_416_997_969_522),
    ),
    ("text_config.rel_l2_clip_threshold", Pin::F(8.0)),
    ("text_config.local_layer_ids", Pin::List(LOCAL_LAYER_IDS)),
    ("text_config.sconv_kernel_size", Pin::U(4)),
    ("text_config.final_logit_softcapping", Pin::F(30.0)),
    ("text_config.sliding_window_size", Pin::U(1024)),
    ("text_config.n_layers_per_attn_res_block", Pin::U(6)),
    ("text_config.attn_res_normalize_values", Pin::B(true)),
    ("text_config.n_routed_experts", Pin::U(128)),
    ("text_config.num_experts_per_tok", Pin::U(8)),
    ("text_config.n_shared_experts", Pin::U(0)),
    ("text_config.intermediate_size", Pin::U(1152)),
    ("text_config.mlp_gate_softcap", Pin::F(4.0)),
    ("text_config.mlp_up_softcap", Pin::F(25.0)),
    ("text_config.route_scale", Pin::F(8.0)),
    ("text_config.use_gate_bias", Pin::B(true)),
    ("text_config.loop_config.core_start", Pin::U(6)),
    ("text_config.loop_config.core_end", Pin::U(18)),
    ("text_config.loop_config.num_passes", Pin::U(3)),
    ("text_config.loop_config.gate_rank", Pin::U(64)),
    ("text_config.loop_config.is_varloop", Pin::B(false)),
    // vision
    ("vision_config.model_type", Pin::S("inkling2_vision")),
    ("vision_config.text_hidden_size", Pin::U(2304)),
    ("vision_config.temporal_patch_size", Pin::U(2)),
    ("vision_config.native_patch_size", Pin::U(20)),
    ("vision_config.adapter_merge_size", Pin::U(2)),
    ("vision_config.projection_hidden_dim", Pin::U(4096)),
    ("vision_config.projector_bias", Pin::B(false)),
    ("vision_config.hidden_size", Pin::U(1024)),
    ("vision_config.num_hidden_layers", Pin::U(23)),
    ("vision_config.num_attention_heads", Pin::U(16)),
    ("vision_config.mlp_ratio", Pin::F(4.0)),
    ("vision_config.posemb_grid_size", Pin::U(32)),
    ("vision_config.layer_norm_eps", Pin::F(1e-5)),
];

/// Root keys read (beside the objects).
const ROOT_KEYS: &[&str] = &[
    "architectures",
    "model_type",
    "eos_token_id",
    "text_config",
    "vision_config",
    "mtp_config",
    "quantization_config",
];
/// Root keys that may appear and are not read.
pub const ROOT_IGNORED: &[&str] = &[
    "transformers_version",
    "_name_or_path",
    "torch_dtype",
    "dtype",
];
/// The one `text_config` key that is read but not pinned (the forward never needs the published maximum).
const TEXT_UNPINNED: &[&str] = &["model_max_length"];

/// `text_config.loop_config`: layers `core_start..core_end` run `num_passes` times.
#[derive(Clone, Debug, PartialEq)]
pub struct LoopConfig {
    pub core_start: u32,
    pub core_end: u32,
    pub num_passes: u32,
    pub gate_rank: u32,
    pub is_varloop: bool,
}

/// `text_config`.
#[derive(Clone, Debug, PartialEq)]
pub struct TextConfig {
    pub model_max_length: u64,
    pub hidden_size: u32,
    pub num_hidden_layers: u32,
    pub vocab_size: u32,
    pub unpadded_vocab_size: u32,
    pub num_attention_heads: u32,
    pub num_key_value_heads: u32,
    pub head_dim: u32,
    pub swa_head_dim: u32,
    pub swa_num_attention_heads: u32,
    pub swa_num_key_value_heads: u32,
    pub d_rel: u32,
    pub rel_extent: u32,
    pub q_bias: bool,
    pub o_bias: bool,
    pub log_scaling_n_floor: u32,
    pub log_scaling_alpha: f32,
    pub rms_norm_eps: f32,
    pub use_value_norm_no_gamma: bool,
    pub qk_l2_clip_threshold: f32,
    pub rel_l2_clip_threshold: f32,
    pub local_layer_ids: Vec<u32>,
    pub sconv_kernel_size: u32,
    pub final_logit_softcapping: f32,
    pub sliding_window_size: u32,
    pub n_layers_per_attn_res_block: u32,
    pub attn_res_normalize_values: bool,
    pub n_routed_experts: u32,
    pub num_experts_per_tok: u32,
    pub n_shared_experts: u32,
    pub intermediate_size: u32,
    pub mlp_gate_softcap: f32,
    pub mlp_up_softcap: f32,
    pub route_scale: f32,
    pub use_gate_bias: bool,
    pub loop_config: LoopConfig,
}

/// `vision_config`.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionConfig {
    pub text_hidden_size: u32,
    pub temporal_patch_size: u32,
    pub native_patch_size: u32,
    pub adapter_merge_size: u32,
    pub projection_hidden_dim: u32,
    pub projector_bias: bool,
    pub hidden_size: u32,
    pub num_hidden_layers: u32,
    pub num_attention_heads: u32,
    pub mlp_ratio: f32,
    pub posemb_grid_size: u32,
    pub layer_norm_eps: f32,
}

/// The whole config.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub eos_token_id: u32,
    pub text: TextConfig,
    pub vision: VisionConfig,
}

/// Reads fields of one object, remembering which keys were read so the rest can be refused as unknown.
struct Obj<'a> {
    path: &'a str,
    map: &'a Map<String, Value>,
    read: Vec<&'a str>,
}

impl<'a> Obj<'a> {
    fn new(path: &'a str, map: &'a Map<String, Value>) -> Self {
        Obj {
            path,
            map,
            read: Vec::new(),
        }
    }

    fn name(&self, key: &str) -> String {
        if self.path.is_empty() {
            key.to_string()
        } else {
            format!("{}.{key}", self.path)
        }
    }

    fn get(&mut self, key: &'a str) -> R<&'a Value> {
        self.read.push(key);
        self.map
            .get(key)
            .ok_or_else(|| ConfigError::Missing(self.name(key)))
    }

    fn malformed(&self, key: &str, want: &'static str) -> ConfigError {
        ConfigError::Malformed {
            field: self.name(key),
            want,
        }
    }

    fn u32(&mut self, key: &'a str) -> R<u32> {
        let v = self.get(key)?;
        v.as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| self.malformed(key, "an unsigned 32-bit integer"))
    }

    fn u64(&mut self, key: &'a str) -> R<u64> {
        let v = self.get(key)?;
        v.as_u64()
            .ok_or_else(|| self.malformed(key, "an unsigned integer"))
    }

    fn f32(&mut self, key: &'a str) -> R<f32> {
        let v = self.get(key)?;
        v.as_f64()
            .filter(|f| f.is_finite())
            .map(|f| f as f32)
            .ok_or_else(|| self.malformed(key, "a finite number"))
    }

    fn bool(&mut self, key: &'a str) -> R<bool> {
        let v = self.get(key)?;
        v.as_bool()
            .ok_or_else(|| self.malformed(key, "true or false"))
    }

    fn str(&mut self, key: &'a str) -> R<&'a str> {
        let v = self.get(key)?;
        v.as_str().ok_or_else(|| self.malformed(key, "a string"))
    }

    fn u32_list(&mut self, key: &'a str) -> R<Vec<u32>> {
        let v = self.get(key)?;
        let bad = || self.malformed(key, "a list of unsigned 32-bit integers");
        v.as_array()
            .ok_or_else(bad)?
            .iter()
            .map(|x| {
                x.as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or_else(bad)
            })
            .collect()
    }

    fn obj(&mut self, key: &'a str) -> R<&'a Map<String, Value>> {
        let v = self.get(key)?;
        v.as_object()
            .ok_or_else(|| self.malformed(key, "an object"))
    }

    /// Refuses every key not read and not in `allowed`.
    fn finish(&self, allowed: &[&str]) -> R<()> {
        for k in self.map.keys() {
            if !self.read.contains(&k.as_str()) && !allowed.contains(&k.as_str()) {
                return Err(ConfigError::UnknownKey(self.name(k)));
            }
        }
        Ok(())
    }
}

fn geometry(field: &str, why: impl Into<String>) -> ConfigError {
    ConfigError::Geometry {
        field: field.into(),
        why: why.into(),
    }
}

/// Checks every value of [`PINNED`] against the JSON, in table order, pinning
/// `quantization_config.quant_method` to `quant_method`. The first difference is the error.
fn check_pinned_for(root: &Value, quant_method: &'static str) -> R<()> {
    for &(path, pin) in PINNED {
        let pin = if path == "quantization_config.quant_method" {
            Pin::S(quant_method)
        } else {
            pin
        };
        let mut v = root;
        let mut end = 0;
        for part in path.split('.') {
            end += part.len();
            v = v
                .get(part)
                .ok_or_else(|| ConfigError::Missing(path[..end].to_string()))?;
            end += 1;
        }
        let (typed, want) = match pin {
            Pin::U(_) => (v.is_u64(), "an unsigned integer"),
            Pin::F(_) => (v.is_number(), "a number"),
            Pin::B(_) => (v.is_boolean(), "true or false"),
            Pin::S(_) => (v.is_string(), "a string"),
            Pin::List(_) => (v.is_array(), "a list"),
        };
        if !typed {
            return Err(ConfigError::Malformed {
                field: path.to_string(),
                want,
            });
        }
        let ok = match pin {
            Pin::U(w) => v.as_u64() == Some(w),
            Pin::F(w) => v.as_f64().is_some_and(|g| g as f32 == w as f32),
            Pin::B(w) => v.as_bool() == Some(w),
            Pin::S(w) => v.as_str() == Some(w),
            Pin::List(w) => v.as_array().is_some_and(|a| {
                a.len() == w.len() && a.iter().zip(w.iter()).all(|(x, y)| x.as_u64() == Some(*y))
            }),
        };
        if !ok {
            return Err(ConfigError::Refused {
                field: path.to_string(),
                got: v.to_string(),
                want: pin.want(),
            });
        }
    }
    Ok(())
}

/// Checks every value of [`PINNED`] against the JSON, in table order. The first difference is the error.
pub fn check_pinned(root: &Value) -> R<()> {
    check_pinned_for(root, "hrnax")
}

impl Config {
    /// Parses and pins a real `hrnax-v1` Inkling 2 Mini pack (`quantization_config.quant_method == "hrnax"`).
    pub fn from_json(text: &str) -> R<Config> {
        let root: Value =
            serde_json::from_str(text).map_err(|e| ConfigError::Json(e.to_string()))?;
        // Pins first, so a changed size is refused by its own name, not by a geometry rule it breaks.
        check_pinned(&root)?;
        Self::parse_value(&root)
    }

    /// Alias for [`Config::from_json`].
    pub fn from_json_hrnax(text: &str) -> R<Config> {
        Self::from_json(text)
    }

    /// Parses without pinning (toy packs, fixtures). Unknown keys and an uncomputable geometry are still refused.
    pub fn parse(text: &str) -> R<Config> {
        let root: Value =
            serde_json::from_str(text).map_err(|e| ConfigError::Json(e.to_string()))?;
        Self::parse_value(&root)
    }

    fn parse_value(root: &Value) -> R<Config> {
        let map = root
            .as_object()
            .ok_or_else(|| ConfigError::Json("the root is not an object".into()))?;
        let mut r = Obj::new("", map);
        let model_type = r.str("model_type")?;
        if model_type != crate::MODEL_TYPE {
            return Err(ConfigError::Refused {
                field: "model_type".into(),
                got: format!("\"{model_type}\""),
                want: format!("\"{}\"", crate::MODEL_TYPE),
            });
        }
        let eos_token_id = r.u32("eos_token_id")?;
        let q = r.obj("quantization_config")?;
        let mut qr = Obj::new("quantization_config", q);
        qr.str("quant_method")?;
        // `mtp_config`: read and ignored (EI-D5); it must be an object when present.
        if map.contains_key("mtp_config") {
            r.obj("mtp_config")?;
        }
        if map.contains_key("architectures") {
            r.get("architectures")?;
        }
        let text = parse_text(r.obj("text_config")?)?;
        let vision = parse_vision(r.obj("vision_config")?)?;
        r.finish(&[ROOT_KEYS, ROOT_IGNORED].concat())?;
        let c = Config {
            eos_token_id,
            text,
            vision,
        };
        c.check_geometry()?;
        Ok(c)
    }

    /// What every config, pinned or not, must satisfy for the forward to be computable.
    fn check_geometry(&self) -> R<()> {
        let t = &self.text;
        let v = &self.vision;
        let nonzero = [
            ("text_config.hidden_size", t.hidden_size),
            ("text_config.num_hidden_layers", t.num_hidden_layers),
            ("text_config.vocab_size", t.vocab_size),
            ("text_config.unpadded_vocab_size", t.unpadded_vocab_size),
            ("text_config.num_attention_heads", t.num_attention_heads),
            ("text_config.num_key_value_heads", t.num_key_value_heads),
            ("text_config.head_dim", t.head_dim),
            ("text_config.d_rel", t.d_rel),
            ("text_config.rel_extent", t.rel_extent),
            ("text_config.sconv_kernel_size", t.sconv_kernel_size),
            ("text_config.sliding_window_size", t.sliding_window_size),
            (
                "text_config.n_layers_per_attn_res_block",
                t.n_layers_per_attn_res_block,
            ),
            ("text_config.n_routed_experts", t.n_routed_experts),
            ("text_config.num_experts_per_tok", t.num_experts_per_tok),
            ("text_config.intermediate_size", t.intermediate_size),
            (
                "text_config.loop_config.num_passes",
                t.loop_config.num_passes,
            ),
            ("text_config.loop_config.gate_rank", t.loop_config.gate_rank),
            ("vision_config.hidden_size", v.hidden_size),
            ("vision_config.num_hidden_layers", v.num_hidden_layers),
            ("vision_config.num_attention_heads", v.num_attention_heads),
            ("vision_config.native_patch_size", v.native_patch_size),
            ("vision_config.adapter_merge_size", v.adapter_merge_size),
            (
                "vision_config.projection_hidden_dim",
                v.projection_hidden_dim,
            ),
            ("vision_config.posemb_grid_size", v.posemb_grid_size),
        ];
        for (f, x) in nonzero {
            if x == 0 {
                return Err(geometry(f, "must not be 0"));
            }
        }
        if !t.num_attention_heads.is_multiple_of(t.num_key_value_heads) {
            return Err(geometry(
                "text_config.num_key_value_heads",
                "does not divide num_attention_heads",
            ));
        }
        if (
            t.swa_head_dim,
            t.swa_num_attention_heads,
            t.swa_num_key_value_heads,
        ) != (t.head_dim, t.num_attention_heads, t.num_key_value_heads)
        {
            return Err(geometry(
                "text_config.swa_head_dim",
                "sliding layers with their own head geometry are not built",
            ));
        }
        if t.unpadded_vocab_size > t.vocab_size {
            return Err(geometry(
                "text_config.unpadded_vocab_size",
                "larger than vocab_size",
            ));
        }
        if t.num_experts_per_tok > t.n_routed_experts {
            return Err(geometry(
                "text_config.num_experts_per_tok",
                "larger than n_routed_experts",
            ));
        }
        let n = t.num_hidden_layers;
        let mut prev = None;
        for &l in &t.local_layer_ids {
            if l >= n || prev.is_some_and(|p| l <= p) {
                return Err(geometry(
                    "text_config.local_layer_ids",
                    "not strictly increasing layer ids below num_hidden_layers",
                ));
            }
            prev = Some(l);
        }
        let lc = &t.loop_config;
        if lc.core_start >= lc.core_end || lc.core_end > n {
            return Err(geometry(
                "text_config.loop_config.core_end",
                "want core_start < core_end <= num_hidden_layers",
            ));
        }
        if v.text_hidden_size != t.hidden_size {
            return Err(geometry(
                "vision_config.text_hidden_size",
                "differs from text_config.hidden_size",
            ));
        }
        if !v.hidden_size.is_multiple_of(v.num_attention_heads) {
            return Err(geometry(
                "vision_config.num_attention_heads",
                "does not divide hidden_size",
            ));
        }
        Ok(())
    }
}

fn parse_text(map: &Map<String, Value>) -> R<TextConfig> {
    let mut r = Obj::new("text_config", map);
    r.str("model_type")?;
    r.str("torch_dtype")?;
    let lc = r.obj("loop_config")?;
    let mut l = Obj::new("text_config.loop_config", lc);
    let loop_config = LoopConfig {
        core_start: l.u32("core_start")?,
        core_end: l.u32("core_end")?,
        num_passes: l.u32("num_passes")?,
        gate_rank: l.u32("gate_rank")?,
        is_varloop: l.bool("is_varloop")?,
    };
    l.finish(&[])?;
    let t = TextConfig {
        model_max_length: r.u64("model_max_length")?,
        hidden_size: r.u32("hidden_size")?,
        num_hidden_layers: r.u32("num_hidden_layers")?,
        vocab_size: r.u32("vocab_size")?,
        unpadded_vocab_size: r.u32("unpadded_vocab_size")?,
        num_attention_heads: r.u32("num_attention_heads")?,
        num_key_value_heads: r.u32("num_key_value_heads")?,
        head_dim: r.u32("head_dim")?,
        swa_head_dim: r.u32("swa_head_dim")?,
        swa_num_attention_heads: r.u32("swa_num_attention_heads")?,
        swa_num_key_value_heads: r.u32("swa_num_key_value_heads")?,
        d_rel: r.u32("d_rel")?,
        rel_extent: r.u32("rel_extent")?,
        q_bias: r.bool("q_bias")?,
        o_bias: r.bool("o_bias")?,
        log_scaling_n_floor: r.u32("log_scaling_n_floor")?,
        log_scaling_alpha: r.f32("log_scaling_alpha")?,
        rms_norm_eps: r.f32("rms_norm_eps")?,
        use_value_norm_no_gamma: r.bool("use_value_norm_no_gamma")?,
        qk_l2_clip_threshold: r.f32("qk_l2_clip_threshold")?,
        rel_l2_clip_threshold: r.f32("rel_l2_clip_threshold")?,
        local_layer_ids: r.u32_list("local_layer_ids")?,
        sconv_kernel_size: r.u32("sconv_kernel_size")?,
        final_logit_softcapping: r.f32("final_logit_softcapping")?,
        sliding_window_size: r.u32("sliding_window_size")?,
        n_layers_per_attn_res_block: r.u32("n_layers_per_attn_res_block")?,
        attn_res_normalize_values: r.bool("attn_res_normalize_values")?,
        n_routed_experts: r.u32("n_routed_experts")?,
        num_experts_per_tok: r.u32("num_experts_per_tok")?,
        n_shared_experts: r.u32("n_shared_experts")?,
        intermediate_size: r.u32("intermediate_size")?,
        mlp_gate_softcap: r.f32("mlp_gate_softcap")?,
        mlp_up_softcap: r.f32("mlp_up_softcap")?,
        route_scale: r.f32("route_scale")?,
        use_gate_bias: r.bool("use_gate_bias")?,
        loop_config,
    };
    r.finish(TEXT_UNPINNED)?;
    Ok(t)
}

fn parse_vision(map: &Map<String, Value>) -> R<VisionConfig> {
    let mut r = Obj::new("vision_config", map);
    r.str("model_type")?;
    let v = VisionConfig {
        text_hidden_size: r.u32("text_hidden_size")?,
        temporal_patch_size: r.u32("temporal_patch_size")?,
        native_patch_size: r.u32("native_patch_size")?,
        adapter_merge_size: r.u32("adapter_merge_size")?,
        projection_hidden_dim: r.u32("projection_hidden_dim")?,
        projector_bias: r.bool("projector_bias")?,
        hidden_size: r.u32("hidden_size")?,
        num_hidden_layers: r.u32("num_hidden_layers")?,
        num_attention_heads: r.u32("num_attention_heads")?,
        mlp_ratio: r.f32("mlp_ratio")?,
        posemb_grid_size: r.u32("posemb_grid_size")?,
        layer_norm_eps: r.f32("layer_norm_eps")?,
    };
    r.finish(&[])?;
    Ok(v)
}

impl TextConfig {
    /// Layers with full attention (not in `local_layer_ids`).
    pub fn full_layers(&self) -> Vec<u32> {
        (0..self.num_hidden_layers)
            .filter(|l| !self.local_layer_ids.contains(l))
            .collect()
    }

    pub fn is_full(&self, layer: u32) -> bool {
        !self.local_layer_ids.contains(&layer)
    }

    /// True for the layers that run `num_passes` times.
    pub fn is_looped(&self, layer: u32) -> bool {
        (self.loop_config.core_start..self.loop_config.core_end).contains(&layer)
    }

    /// Layers in the loop block.
    pub fn looped_layers(&self) -> u32 {
        self.loop_config.core_end - self.loop_config.core_start
    }

    /// Visits of one token: each layer once, the loop block `num_passes` times (48 for the published pack).
    pub fn visits(&self) -> u32 {
        self.num_hidden_layers + self.looped_layers() * (self.loop_config.num_passes - 1)
    }

    /// Query width `num_attention_heads × head_dim`.
    pub fn q_width(&self) -> u32 {
        self.num_attention_heads * self.head_dim
    }

    /// Key / value width `num_key_value_heads × head_dim`.
    pub fn kv_width(&self) -> u32 {
        self.num_key_value_heads * self.head_dim
    }

    /// Rows of `unembed`: `vocab_size` rounded up to a multiple of 128 (201,088 for the published pack).
    pub fn padded_vocab(&self) -> u32 {
        self.vocab_size.div_ceil(128) * 128
    }
}

impl VisionConfig {
    /// `vision_config` alone, without the pins (T14's tiny fixtures; geometry and unknown keys still checked).
    pub fn from_json(v: &Value) -> Result<VisionConfig, ConfigError> {
        let map = v
            .as_object()
            .ok_or_else(|| ConfigError::Json("vision_config is not an object".into()))?;
        parse_vision(map)
    }

    /// Head width `hidden_size / num_attention_heads`.
    pub fn head_dim(&self) -> u32 {
        self.hidden_size / self.num_attention_heads.max(1)
    }

    /// Width of one merged patch group entering `proj_in`: `adapter_merge_size² × hidden_size`.
    pub fn merged_width(&self) -> u32 {
        self.adapter_merge_size * self.adapter_merge_size * self.hidden_size
    }

    /// MLP width `mlp_ratio × hidden_size`.
    pub fn mlp_width(&self) -> u32 {
        (self.mlp_ratio * self.hidden_size as f32).round() as u32
    }

    /// Inputs of the patch embedding: 3 colours × patch².
    pub fn patch_inputs(&self) -> u32 {
        3 * self.native_patch_size * self.native_patch_size
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn hrnax_pinned_config_accepts_root_dtype() {
        let mut v: Value =
            serde_json::from_str(include_str!("../tests/data/inkling2_config.json")).unwrap();
        let obj = v.as_object_mut().unwrap();
        obj.insert("dtype".into(), json!("bfloat16"));
        obj.insert(
            "quantization_config".into(),
            json!({
                "quant_method": "hrnax",
                "format_version": 1,
                "scale_granularity": "per_row",
                "rotation": "h128_p_h128",
                "mid_riser": true,
                "act_dtype": "float16",
            }),
        );
        let cfg = Config::from_json_hrnax(&v.to_string()).unwrap();
        assert_eq!(cfg.text.hidden_size, 2304);
        assert_eq!(cfg.text.num_hidden_layers, 24);
    }
}
