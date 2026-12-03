//! Page-rounded Metal memory bill for Parakeet-TDT-0.6B (v2 & v3, header-only: reads zero tensor bodies).

use std::path::Path;

use gpu_rt::scratch::fine_class_of;
use safetensors_mmap::Pack;

use crate::admit::{AdmitReport, admit_pack, expected_tensors};
use crate::config::{ParakeetConfig, subsampling_out_len};
use crate::error::Result;

/// Metal allocation page granularity (16 KiB).
pub const ROUND: u64 = 16 << 10;

/// Default load/compile safety margin (32 MiB).
pub const SAFETY_DEFAULT: u64 = 32 << 20;

/// `Ops` BF16 sigmoid lookup table size (`65,536 * 2` bytes = 128 KiB).
const OPS_SIGMOID_TABLE_BYTES: u64 = 131_072;

/// Parameters controlling the Parakeet-TDT memory bill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParakeetBillParams {
    /// Maximum utterance duration in seconds covered by the ephemeral scratch bill (default `30 s`).
    pub max_audio_sec: u32,
}

impl Default for ParakeetBillParams {
    fn default() -> Self {
        ParakeetBillParams { max_audio_sec: 30 }
    }
}

/// Page-rounded Metal memory bill for a Parakeet-TDT-0.6B (v2 & v3) pack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParakeetBill {
    /// Raw on-disk safetensors payload bytes (`~2,357 MiB` v2 / `~2,392 MiB` v3 for F32).
    pub disk_bytes: u64,
    /// Unrounded BF16 weight bytes after BatchNorm folding (`~1.15 GiB` v2 / `~1.17 GiB` v3).
    pub raw_bf16_weights_bytes: u64,
    /// Page-rounded (16 KiB) Metal device weight buffer bytes (encoder + `joint.enc` + `Ops` LUT).
    pub device_weights_bytes: u64,
    /// Host-resident BF16/F32 predictor + joint weights (`decoder.prediction.*` + `joint.{pred,joint_net.2}`).
    pub host_weights_bytes: u64,
    /// Total weight bytes (`device_weights_bytes + host_weights_bytes`).
    pub weights_bytes: u64,
    /// Ephemeral Metal scratch bytes for one utterance up to `max_audio_sec`.
    pub scratch_bytes: u64,
    /// Load/compile safety margin bytes.
    pub safety_bytes: u64,
    /// Total billed Metal memory (`device_weights_bytes + scratch_bytes + safety_bytes`).
    pub total_device_bytes: u64,
    /// Total billed process memory (`weights_bytes + scratch_bytes + safety_bytes`).
    pub total_bytes: u64,
    /// Number of Metal weight buffers allocated on the device.
    pub device_weight_buffers: u64,
}

impl ParakeetBill {
    /// Total billed memory in GiB (`total_bytes / 2^30`).
    pub fn total_gib(&self) -> f64 {
        self.total_bytes as f64 / (1u64 << 30) as f64
    }

    /// Page-rounded device + host weight memory in GiB (`weights_bytes / 2^30`).
    pub fn weights_gib(&self) -> f64 {
        self.weights_bytes as f64 / (1u64 << 30) as f64
    }

    /// Page-rounded Metal device weight memory in GiB (`device_weights_bytes / 2^30`).
    pub fn device_weights_gib(&self) -> f64 {
        self.device_weights_bytes as f64 / (1u64 << 30) as f64
    }

    /// Ephemeral Metal scratch memory in GiB (`scratch_bytes / 2^30`).
    pub fn scratch_gib(&self) -> f64 {
        self.scratch_bytes as f64 / (1u64 << 30) as f64
    }
}

/// Rounds `bytes` up to the Metal page size ([`ROUND`] = 16 KiB), minimum one page for nonzero buffers.
pub const fn round_page(bytes: u64) -> u64 {
    if bytes == 0 {
        0
    } else {
        bytes.div_ceil(ROUND) * ROUND
    }
}

/// Computes the header-only admission report and memory bill directly from a pack directory.
pub fn bill_dir(dir: &Path, params: ParakeetBillParams) -> Result<(AdmitReport, ParakeetBill)> {
    let config = ParakeetConfig::from_dir(dir)?;
    let pack = Pack::open(dir)?;
    let report = admit_pack(&config, &pack)?;
    report.require_admitted()?;
    let bill = compute_bill(&report, &pack, params);
    Ok((report, bill))
}

/// Computes the page-rounded Metal memory bill from an [`AdmitReport`] and opened [`Pack`].
pub fn compute_bill(report: &AdmitReport, pack: &Pack, params: ParakeetBillParams) -> ParakeetBill {
    let specs = expected_tensors(&report.config);
    let mut device_weights_bytes = round_page(OPS_SIGMOID_TABLE_BYTES);
    let mut host_weights_bytes = 0u64;
    let mut device_weight_buffers = 1u64; // Ops sigmoid LUT

    for spec in &specs {
        if spec.folded_bn_source {
            continue;
        }
        let Some(&id) = report.by_name.get(&spec.name) else {
            continue;
        };
        let elems = pack.entry(id).elements().unwrap_or(0);
        let bf16_bytes = elems * 2;
        if spec.name.starts_with("encoder.") || spec.name.starts_with("joint.enc.") {
            device_weights_bytes += round_page(bf16_bytes);
            device_weight_buffers += 1;
        } else {
            // Decoder LSTM + joint.pred + joint.joint_net.2 stay host-resident in BF16 (~17 MiB v2, ~35 MiB v3).
            host_weights_bytes += bf16_bytes;
        }
    }

    // Folded depthwise_conv bias `[d_model]` per encoder layer on Metal (BF16).
    let folded_bias_bytes = round_page((report.config.encoder.d_model as u64) * 2);
    device_weights_bytes += folded_bias_bytes * (report.config.encoder.n_layers as u64);
    device_weight_buffers += report.config.encoder.n_layers as u64;

    let scratch_bytes = compute_encoder_scratch(&report.config, params);
    let safety_bytes = SAFETY_DEFAULT;
    let weights_bytes = device_weights_bytes + host_weights_bytes;
    let total_device_bytes = device_weights_bytes + scratch_bytes + safety_bytes;
    let total_bytes = weights_bytes + scratch_bytes + safety_bytes;

    ParakeetBill {
        disk_bytes: report.disk_bytes,
        raw_bf16_weights_bytes: report.bf16_raw_bytes,
        device_weights_bytes,
        host_weights_bytes,
        weights_bytes,
        scratch_bytes,
        safety_bytes,
        total_device_bytes,
        total_bytes,
        device_weight_buffers,
    }
}

/// Computes peak ephemeral Metal scratch bytes for subsampling + 24L FastConformer (`F32` activations).
fn compute_encoder_scratch(cfg: &ParakeetConfig, params: ParakeetBillParams) -> u64 {
    let sr = u64::from(cfg.preprocessor.sample_rate);
    let hop = cfg.preprocessor.hop_length() as u64;
    let samples = u64::from(params.max_audio_sec.max(1)) * sr;
    let t0 = (samples / hop + 1) as usize;
    let t1 = subsampling_out_len(t0, 1);
    let t2 = subsampling_out_len(t0, 2);
    let t_enc = subsampling_out_len(t0, 3).max(1) as u64;
    let c_sub = cfg.encoder.subsampling_conv_channels as u64;
    let d = cfg.encoder.d_model as u64;
    let ff = cfg.encoder.ff_dim() as u64;
    let act_bytes = 4u64; // Elem::F32

    let mut scratch = 0u64;
    let mut add_buf = |bytes: u64| {
        scratch += round_page(fine_class_of(bytes));
    };

    // Subsampling staging: mel [T0, 128], stage1 [T1, 64, C], stage2 [T2, 32, C], stage3 [T_enc, 16, C]
    add_buf((t0 as u64) * (cfg.encoder.feat_in as u64) * act_bytes);
    add_buf((t1 as u64) * (subsampling_out_len(cfg.encoder.feat_in, 1) as u64) * c_sub * act_bytes);
    add_buf((t2 as u64) * (subsampling_out_len(cfg.encoder.feat_in, 2) as u64) * c_sub * act_bytes);
    add_buf(t_enc * (cfg.encoder.subsampled_freq() as u64) * c_sub * act_bytes);

    // Conformer persistent scratch across all 24 layers:
    // - x, norm_buf, q, k, v, attn_out, tmp_d (7 x [T_enc, d])
    for _ in 0..7 {
        add_buf(t_enc * d * act_bytes);
    }
    // - pos_emb, p_proj (2 x [2*T_enc - 1, d])
    let pos_len = 2 * t_enc - 1;
    for _ in 0..2 {
        add_buf(pos_len * d * act_bytes);
    }
    // - ff_buf (also reused for pw1 [T_enc, 2*d]): [T_enc, max(ff, 2*d)]
    let wide = ff.max(2 * d);
    add_buf(t_enc * wide * act_bytes);
    // - joint.enc output: [T_enc, joint_hidden]
    add_buf(t_enc * (cfg.joint.jointnet.joint_hidden as u64) * act_bytes);

    scratch
}
