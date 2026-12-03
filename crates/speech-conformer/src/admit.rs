//! Header-only admission for Parakeet-TDT-0.6B (v2 & v3) safetensors packs.
//!
//! Opens only the safetensors header (never paging tensor bodies into RAM), verifies all expected
//! tensor names, shapes, and float dtypes (`697` F32 tensors for the 24-layer release pack), and
//! records exact disk vs BF16 device byte totals (accounting for BatchNorm folding into
//! `depthwise_conv`).

use std::collections::{HashMap, HashSet};
use std::path::Path;

use safetensors_mmap::{Dtype, Pack, TensorId};

use crate::config::ParakeetConfig;
use crate::error::{ConformerError, Result};

/// Admission verdict for a Parakeet-TDT pack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdmitStatus {
    Admitted,
    Rejected,
}

/// Expected tensor specification derived from [`ParakeetConfig`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpectedTensor {
    pub name: String,
    pub shape: Vec<u64>,
    /// True if this tensor is consumed by BatchNorm folding at load time and not uploaded as a
    /// standalone buffer.
    pub folded_bn_source: bool,
}

/// Result of header-only admission on a Parakeet-TDT pack.
#[derive(Clone, Debug)]
pub struct AdmitReport {
    pub status: AdmitStatus,
    pub config: ParakeetConfig,
    /// Total tensors in the pack header (`697` for the 24-layer Parakeet-TDT-0.6B v2 & v3 snapshots).
    pub tensor_count: usize,
    /// Total on-disk payload bytes across all admitted tensors (`~2,356.99 MiB` for F32).
    pub disk_bytes: u64,
    /// Raw BF16 payload bytes after casting to BF16 and folding BatchNorm into `depthwise_conv`.
    pub bf16_raw_bytes: u64,
    /// Number of encoder layers whose BatchNorm is folded into `depthwise_conv` at load time.
    pub folded_bn_layers: usize,
    /// Ordered tensor IDs matched by admission.
    pub admitted_tensor_ids: Vec<TensorId>,
    /// Lookup from canonical tensor name to [`TensorId`].
    pub by_name: HashMap<String, TensorId>,
    /// Rejection reasons (empty iff `status == AdmitStatus::Admitted`).
    pub reasons: Vec<String>,
}

impl AdmitReport {
    /// Returns `Ok(())` if admitted, or [`ConformerError::Rejected`] with all reasons joined.
    pub fn require_admitted(&self) -> Result<()> {
        if self.status == AdmitStatus::Admitted {
            Ok(())
        } else {
            Err(ConformerError::Rejected(self.reasons.join("; ")))
        }
    }
}

/// Builds the complete expected tensor table for a [`ParakeetConfig`].
///
/// For the standard 24-layer Parakeet-TDT-0.6B v2 (`vocab_size = 1024`) and v3
/// (`vocab_size = 8192`) configs, this produces exactly `697` entries:
/// - `12` subsampling (`encoder.pre_encode.*`)
/// - `24 * 28 = 672` FastConformer layer tensors (`encoder.layers.{0..23}.*`)
/// - `7` prediction network (`decoder.prediction.*`)
/// - `6` joint network (`joint.*`)
pub fn expected_tensors(cfg: &ParakeetConfig) -> Vec<ExpectedTensor> {
    let mut out = Vec::with_capacity(25 + 28 * cfg.encoder.n_layers);
    let mut push = |name: String, shape: &[usize], folded_bn_source: bool| {
        out.push(ExpectedTensor {
            name,
            shape: shape.iter().map(|&d| d as u64).collect(),
            folded_bn_source,
        });
    };

    let c_sub = cfg.encoder.subsampling_conv_channels;
    let out_in = cfg.encoder.subsampling_out_in_features();
    let d = cfg.encoder.d_model;
    let ff = cfg.encoder.ff_dim();
    let h = cfg.encoder.n_heads;
    let hd = cfg.encoder.head_dim();
    let k = cfg.encoder.conv_kernel_size;

    // 1. Subsampling (12 tensors)
    push(
        "encoder.pre_encode.conv.0.weight".into(),
        &[c_sub, 3, 3, 1],
        false,
    );
    push("encoder.pre_encode.conv.0.bias".into(), &[c_sub], false);
    push(
        "encoder.pre_encode.conv.2.weight".into(),
        &[c_sub, 3, 3, 1],
        false,
    );
    push("encoder.pre_encode.conv.2.bias".into(), &[c_sub], false);
    push(
        "encoder.pre_encode.conv.3.weight".into(),
        &[c_sub, 1, 1, c_sub],
        false,
    );
    push("encoder.pre_encode.conv.3.bias".into(), &[c_sub], false);
    push(
        "encoder.pre_encode.conv.5.weight".into(),
        &[c_sub, 3, 3, 1],
        false,
    );
    push("encoder.pre_encode.conv.5.bias".into(), &[c_sub], false);
    push(
        "encoder.pre_encode.conv.6.weight".into(),
        &[c_sub, 1, 1, c_sub],
        false,
    );
    push("encoder.pre_encode.conv.6.bias".into(), &[c_sub], false);
    push("encoder.pre_encode.out.weight".into(), &[d, out_in], false);
    push("encoder.pre_encode.out.bias".into(), &[d], false);

    // 2. FastConformer layers (28 tensors each)
    for l in 0..cfg.encoder.n_layers {
        let p = format!("encoder.layers.{l}");
        // FFN1
        push(format!("{p}.norm_feed_forward1.weight"), &[d], false);
        push(format!("{p}.norm_feed_forward1.bias"), &[d], false);
        push(format!("{p}.feed_forward1.linear1.weight"), &[ff, d], false);
        push(format!("{p}.feed_forward1.linear2.weight"), &[d, ff], false);
        // Self-attention
        push(format!("{p}.norm_self_att.weight"), &[d], false);
        push(format!("{p}.norm_self_att.bias"), &[d], false);
        push(format!("{p}.self_attn.linear_q.weight"), &[d, d], false);
        push(format!("{p}.self_attn.linear_k.weight"), &[d, d], false);
        push(format!("{p}.self_attn.linear_v.weight"), &[d, d], false);
        push(format!("{p}.self_attn.linear_pos.weight"), &[d, d], false);
        push(format!("{p}.self_attn.linear_out.weight"), &[d, d], false);
        push(format!("{p}.self_attn.pos_bias_u"), &[h, hd], false);
        push(format!("{p}.self_attn.pos_bias_v"), &[h, hd], false);
        // Conv module
        push(format!("{p}.norm_conv.weight"), &[d], false);
        push(format!("{p}.norm_conv.bias"), &[d], false);
        push(
            format!("{p}.conv.pointwise_conv1.weight"),
            &[2 * d, 1, d],
            false,
        );
        push(format!("{p}.conv.depthwise_conv.weight"), &[d, k, 1], false);
        push(format!("{p}.conv.batch_norm.weight"), &[d], true);
        push(format!("{p}.conv.batch_norm.bias"), &[d], true);
        push(format!("{p}.conv.batch_norm.running_mean"), &[d], true);
        push(format!("{p}.conv.batch_norm.running_var"), &[d], true);
        push(
            format!("{p}.conv.pointwise_conv2.weight"),
            &[d, 1, d],
            false,
        );
        // FFN2
        push(format!("{p}.norm_feed_forward2.weight"), &[d], false);
        push(format!("{p}.norm_feed_forward2.bias"), &[d], false);
        push(format!("{p}.feed_forward2.linear1.weight"), &[ff, d], false);
        push(format!("{p}.feed_forward2.linear2.weight"), &[d, ff], false);
        // Final layer norm
        push(format!("{p}.norm_out.weight"), &[d], false);
        push(format!("{p}.norm_out.bias"), &[d], false);
    }

    // 3. TDT Prediction network (1 + 3 * pred_rnn_layers = 7 tensors)
    let ph = cfg.decoder.prednet.pred_hidden;
    let vocab_plus_blank = cfg.embed_rows();
    push(
        "decoder.prediction.embed.weight".into(),
        &[vocab_plus_blank, ph],
        false,
    );
    for l in 0..cfg.decoder.prednet.pred_rnn_layers {
        let p = format!("decoder.prediction.dec_rnn.lstm.{l}");
        push(format!("{p}.Wx"), &[4 * ph, ph], false);
        push(format!("{p}.Wh"), &[4 * ph, ph], false);
        push(format!("{p}.bias"), &[4 * ph], false);
    }

    // 4. Joint network (6 tensors)
    let jh = cfg.joint.jointnet.joint_hidden;
    let jout = cfg.joint_output_dim();
    push("joint.enc.weight".into(), &[jh, d], false);
    push("joint.enc.bias".into(), &[jh], false);
    push("joint.pred.weight".into(), &[jh, ph], false);
    push("joint.pred.bias".into(), &[jh], false);
    push("joint.joint_net.2.weight".into(), &[jout, jh], false);
    push("joint.joint_net.2.bias".into(), &[jout], false);

    out
}

/// Checks whether a safetensors dtype is a supported floating-point source dtype for BF16 streaming.
fn is_supported_float(dt: Option<Dtype>) -> bool {
    matches!(dt, Some(Dtype::F32 | Dtype::BF16 | Dtype::F16))
}

/// Admits a Parakeet-TDT directory header-only (`config.json` + `*.safetensors` headers).
pub fn admit_dir(dir: &Path) -> Result<AdmitReport> {
    let config = ParakeetConfig::from_dir(dir)?;
    let pack = Pack::open(dir)?;
    admit_pack(&config, &pack)
}

/// Admits an already-opened [`Pack`] against `config` (header-only).
pub fn admit_pack(config: &ParakeetConfig, pack: &Pack) -> Result<AdmitReport> {
    config.validate()?;
    let specs = expected_tensors(config);
    let expected_names: HashSet<&str> = specs.iter().map(|s| s.name.as_str()).collect();

    let mut reasons = Vec::new();
    let mut admitted_tensor_ids = Vec::with_capacity(specs.len());
    let mut by_name = HashMap::with_capacity(specs.len());
    let mut disk_bytes = 0u64;
    let mut bf16_raw_bytes = 0u64;

    for spec in &specs {
        let Some(id) = pack.find(&spec.name) else {
            reasons.push(format!("missing tensor `{}`", spec.name));
            continue;
        };
        let entry = pack.entry(id);
        if entry.shape != spec.shape {
            reasons.push(format!(
                "tensor `{}` shape {:?} != expected {:?}",
                spec.name, entry.shape, spec.shape
            ));
            continue;
        }
        if !is_supported_float(entry.dtype) {
            reasons.push(format!(
                "tensor `{}` unsupported dtype `{}` (expected F32/BF16/F16)",
                spec.name, entry.dtype_raw
            ));
            continue;
        }
        disk_bytes += entry.len();
        if !spec.folded_bn_source {
            let elems = entry.elements().unwrap_or(0);
            bf16_raw_bytes += elems * 2;
        }
        admitted_tensor_ids.push(id);
        by_name.insert(spec.name.clone(), id);
    }

    // Add one folded BF16 depthwise bias `[d_model]` per encoder layer (replaces 4 BN tensors).
    bf16_raw_bytes += (config.encoder.n_layers as u64) * (config.encoder.d_model as u64) * 2;

    // Reject unexpected extra tensors so nothing silently goes unconsumed.
    let mut extras = Vec::new();
    for id in pack.ids() {
        let entry = pack.entry(id);
        if !expected_names.contains(entry.name.as_str()) {
            extras.push(entry.name.clone());
        }
    }
    if !extras.is_empty() {
        extras.sort();
        reasons.push(format!(
            "{} unexpected tensor(s) (first: `{}`)",
            extras.len(),
            extras[0]
        ));
    }

    let status = if reasons.is_empty() {
        AdmitStatus::Admitted
    } else {
        AdmitStatus::Rejected
    };

    Ok(AdmitReport {
        status,
        config: config.clone(),
        tensor_count: pack.len(),
        disk_bytes,
        bf16_raw_bytes,
        folded_bn_layers: config.encoder.n_layers,
        admitted_tensor_ids,
        by_name,
        reasons,
    })
}

/// Folds `eval()`-mode 1D BatchNorm parameters into a depthwise Conv1D kernel.
///
/// Given `dw_weight` of shape `[C, K]` (`[C, K, 1]` flattened) with no original bias, and
/// BatchNorm `(weight=gamma, bias=beta, running_mean, running_var)` of length `C`:
///
/// - `scale[c] = gamma[c] / sqrt(running_var[c] + eps)`
/// - `w_folded[c, k] = dw_weight[c, k] * scale[c]`
/// - `b_folded[c] = beta[c] - running_mean[c] * scale[c]`
///
/// Computed in `f64` for numerical accuracy and returned as `f32`.
#[allow(clippy::too_many_arguments)]
pub fn fold_batch_norm_1d(
    dw_weight: &[f32],
    channels: usize,
    kernel_size: usize,
    bn_weight: &[f32],
    bn_bias: &[f32],
    running_mean: &[f32],
    running_var: &[f32],
    eps: f32,
) -> Result<(Vec<f32>, Vec<f32>)> {
    if dw_weight.len() != channels * kernel_size {
        return Err(ConformerError::Shape(format!(
            "dw_weight len {} != C*K ({}*{})",
            dw_weight.len(),
            channels,
            kernel_size
        )));
    }
    for (label, slice) in [
        ("bn_weight", bn_weight),
        ("bn_bias", bn_bias),
        ("running_mean", running_mean),
        ("running_var", running_var),
    ] {
        if slice.len() != channels {
            return Err(ConformerError::Shape(format!(
                "{label} len {} != channels ({channels})",
                slice.len()
            )));
        }
    }
    let mut w_out = vec![0.0_f32; channels * kernel_size];
    let mut b_out = vec![0.0_f32; channels];
    let eps64 = f64::from(eps);
    for c in 0..channels {
        let inv_std = 1.0_f64 / (f64::from(running_var[c]) + eps64).sqrt();
        let scale = f64::from(bn_weight[c]) * inv_std;
        b_out[c] = (f64::from(bn_bias[c]) - f64::from(running_mean[c]) * scale) as f32;
        let row_in = &dw_weight[c * kernel_size..(c + 1) * kernel_size];
        let row_out = &mut w_out[c * kernel_size..(c + 1) * kernel_size];
        for k in 0..kernel_size {
            row_out[k] = (f64::from(row_in[k]) * scale) as f32;
        }
    }
    Ok((w_out, b_out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_norm_folding_identity() {
        let c = 4;
        let k = 9;
        let t = 11;
        let pad = k / 2;
        let eps = 1e-5_f32;

        // Deterministic synthetic signal [T, C] and conv/BN weights.
        let x: Vec<f32> = (0..t * c)
            .map(|i| ((i as f32 * 0.37).sin() * 1.7) - 0.2)
            .collect();
        let dw_w: Vec<f32> = (0..c * k)
            .map(|i| ((i as f32 * 0.19).cos()) * 0.5)
            .collect();
        let gamma = vec![1.2, 0.8, -0.6, 1.5];
        let beta = vec![0.1, -0.3, 0.4, -0.05];
        let mean = vec![0.25, -0.4, 0.15, 0.0];
        let var = vec![0.9, 1.4, 0.3, 2.2];

        // Unfolded: DWConv1D -> BatchNorm
        let mut unfolded = vec![0.0_f32; t * c];
        for ti in 0..t {
            for ci in 0..c {
                let mut acc = 0.0_f64;
                for ki in 0..k {
                    let src = ti as isize + ki as isize - pad as isize;
                    if src >= 0 && (src as usize) < t {
                        acc += f64::from(x[src as usize * c + ci]) * f64::from(dw_w[ci * k + ki]);
                    }
                }
                let bn = f64::from(gamma[ci]) * (acc - f64::from(mean[ci]))
                    / (f64::from(var[ci]) + f64::from(eps)).sqrt()
                    + f64::from(beta[ci]);
                unfolded[ti * c + ci] = bn as f32;
            }
        }

        // Folded: DWConv1D with folded weight & bias
        let (w_f, b_f) =
            fold_batch_norm_1d(&dw_w, c, k, &gamma, &beta, &mean, &var, eps).expect("fold");
        let mut folded = vec![0.0_f32; t * c];
        for ti in 0..t {
            for ci in 0..c {
                let mut acc = f64::from(b_f[ci]);
                for ki in 0..k {
                    let src = ti as isize + ki as isize - pad as isize;
                    if src >= 0 && (src as usize) < t {
                        acc += f64::from(x[src as usize * c + ci]) * f64::from(w_f[ci * k + ki]);
                    }
                }
                folded[ti * c + ci] = acc as f32;
            }
        }

        let max_diff = unfolded
            .iter()
            .zip(folded.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 1e-6,
            "BatchNorm folding mismatch: max_diff = {max_diff}"
        );
    }

    #[test]
    fn expected_tensor_count_and_shapes_for_v2_and_v3() {
        for (vocab_size, embed_rows, joint_out) in
            [(1024usize, 1025u64, 1030u64), (8192, 8193, 8198)]
        {
            let vocab: Vec<String> = (0..vocab_size).map(|i| format!("t{i}")).collect();
            let json = serde_json::json!({
                "sample_rate": 16000,
                "preprocessor": { "features": 128, "n_fft": 512 },
                "encoder": {
                    "feat_in": 128, "n_layers": 24, "d_model": 1024, "n_heads": 8,
                    "subsampling": "dw_striding", "subsampling_factor": 8,
                    "subsampling_conv_channels": 256, "ff_expansion_factor": 4,
                    "self_attention_model": "rel_pos", "conv_kernel_size": 9,
                    "conv_norm_type": "batch_norm"
                },
                "decoder": { "vocab_size": vocab_size, "prednet": { "pred_hidden": 640, "pred_rnn_layers": 2 } },
                "joint": {
                    "num_classes": vocab_size, "num_extra_outputs": 5, "vocabulary": vocab,
                    "jointnet": { "joint_hidden": 640, "encoder_hidden": 1024, "pred_hidden": 640 }
                }
            });
            let cfg = ParakeetConfig::from_json_str(&json.to_string()).unwrap();
            let specs = expected_tensors(&cfg);
            assert_eq!(specs.len(), 697);
            let shape_of = |name: &str| {
                specs
                    .iter()
                    .find(|s| s.name == name)
                    .expect("expected tensor")
                    .shape
                    .clone()
            };
            assert_eq!(
                shape_of("decoder.prediction.embed.weight"),
                vec![embed_rows, 640]
            );
            assert_eq!(shape_of("joint.joint_net.2.weight"), vec![joint_out, 640]);
            assert_eq!(shape_of("joint.joint_net.2.bias"), vec![joint_out]);
        }
    }
}
