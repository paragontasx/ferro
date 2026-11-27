//! The text config the twin needs, read from `config.json`'s `text_config`.

use serde_json::Value;

use super::TwinError;

/// Geometry and constants of the text model. Field names follow `config.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct TextConfig {
    pub hidden: usize,
    pub layers: usize,
    pub vocab: usize,
    pub unpadded_vocab: usize,
    /// Full visits: query heads, key heads, head size.
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Sliding visits: query heads, key heads, head size.
    pub swa_heads: usize,
    pub swa_kv_heads: usize,
    pub swa_head_dim: usize,
    pub window: usize,
    pub local_layers: Vec<usize>,
    pub d_rel: usize,
    /// Relative-bias extent of full visits; sliding visits use `window`.
    pub rel_extent: usize,
    pub n_floor: f64,
    pub alpha: f64,
    pub eps: f64,
    pub qk_clip: f64,
    pub rel_clip: f64,
    pub conv_k: usize,
    pub block: usize,
    pub experts: usize,
    pub topk: usize,
    pub inter: usize,
    pub gate_cap: f64,
    pub up_cap: f64,
    pub route_scale: f64,
    pub logit_cap: f64,
    pub core_start: usize,
    pub core_end: usize,
    pub passes: usize,
    pub gate_rank: usize,
}

fn uint(v: &Value, key: &str) -> Result<usize, TwinError> {
    v.get(key)
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .ok_or_else(|| TwinError::Config(format!("`{key}` missing or not an unsigned integer")))
}

fn float(v: &Value, key: &str) -> Result<f64, TwinError> {
    v.get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| TwinError::Config(format!("`{key}` missing or not a number")))
}

impl TextConfig {
    /// From `text_config` (the object, not the whole `config.json`).
    pub fn from_json(t: &Value) -> Result<TextConfig, TwinError> {
        let local_layers = t
            .get("local_layer_ids")
            .and_then(Value::as_array)
            .ok_or_else(|| TwinError::Config("`local_layer_ids` missing".into()))?
            .iter()
            .map(|v| v.as_u64().map(|n| n as usize))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| TwinError::Config("`local_layer_ids` holds a non-integer".into()))?;
        let lp = t.get("loop_config").ok_or_else(|| {
            TwinError::Config("`loop_config` missing (a looped model is required)".into())
        })?;
        let c = TextConfig {
            hidden: uint(t, "hidden_size")?,
            layers: uint(t, "num_hidden_layers")?,
            vocab: uint(t, "vocab_size")?,
            unpadded_vocab: uint(t, "unpadded_vocab_size")?,
            heads: uint(t, "num_attention_heads")?,
            kv_heads: uint(t, "num_key_value_heads")?,
            head_dim: uint(t, "head_dim")?,
            swa_heads: uint(t, "swa_num_attention_heads")?,
            swa_kv_heads: uint(t, "swa_num_key_value_heads")?,
            swa_head_dim: uint(t, "swa_head_dim")?,
            window: uint(t, "sliding_window_size")?,
            local_layers,
            d_rel: uint(t, "d_rel")?,
            rel_extent: uint(t, "rel_extent")?,
            n_floor: float(t, "log_scaling_n_floor")?,
            alpha: float(t, "log_scaling_alpha")?,
            eps: float(t, "rms_norm_eps")?,
            qk_clip: float(t, "qk_l2_clip_threshold")?,
            rel_clip: float(t, "rel_l2_clip_threshold")?,
            conv_k: uint(t, "sconv_kernel_size")?,
            block: uint(t, "n_layers_per_attn_res_block")?,
            experts: uint(t, "n_routed_experts")?,
            topk: uint(t, "num_experts_per_tok")?,
            inter: uint(t, "intermediate_size")?,
            gate_cap: float(t, "mlp_gate_softcap")?,
            up_cap: float(t, "mlp_up_softcap")?,
            route_scale: float(t, "route_scale")?,
            logit_cap: float(t, "final_logit_softcapping")?,
            core_start: uint(lp, "core_start")?,
            core_end: uint(lp, "core_end")?,
            passes: uint(lp, "num_passes")?,
            gate_rank: uint(lp, "gate_rank")?,
        };
        c.check()?;
        Ok(c)
    }

    fn check(&self) -> Result<(), TwinError> {
        let bad = |m: &str| Err(TwinError::Config(m.to_string()));
        if self.core_start > self.core_end || self.core_end > self.layers || self.passes == 0 {
            return bad("loop block outside the layers");
        }
        if !self.heads.is_multiple_of(self.kv_heads)
            || !self.swa_heads.is_multiple_of(self.swa_kv_heads)
        {
            return bad("query heads not a multiple of key heads");
        }
        if self.conv_k < 2 || self.block == 0 || self.topk == 0 || self.topk > self.experts {
            return bad("conv kernel, block or top-k out of range");
        }
        if self.unpadded_vocab > self.vocab {
            return bad("unpadded vocabulary larger than the vocabulary");
        }
        Ok(())
    }

    /// True for a sliding-window layer (`local_layer_ids`).
    pub fn sliding(&self, layer: usize) -> bool {
        self.local_layers.contains(&layer)
    }

    /// True for a layer of the looped core.
    pub fn in_core(&self, layer: usize) -> bool {
        (self.core_start..self.core_end).contains(&layer)
    }

    /// (query heads, key heads, head size) of a layer.
    pub fn attn_geometry(&self, layer: usize) -> (usize, usize, usize) {
        if self.sliding(layer) {
            (self.swa_heads, self.swa_kv_heads, self.swa_head_dim)
        } else {
            (self.heads, self.kv_heads, self.head_dim)
        }
    }

    /// Relative-bias extent of a layer: the window on sliding layers, `rel_extent` on full ones.
    pub fn rel_len(&self, layer: usize) -> usize {
        if self.sliding(layer) {
            self.window
        } else {
            self.rel_extent
        }
    }

    /// The layer of each visit: prelude, the core `passes` times, tail (§5.1).
    pub fn visits(&self) -> Vec<usize> {
        let mut v: Vec<usize> = (0..self.core_start).collect();
        for _ in 0..self.passes {
            v.extend(self.core_start..self.core_end);
        }
        v.extend(self.core_end..self.layers);
        v
    }
}
