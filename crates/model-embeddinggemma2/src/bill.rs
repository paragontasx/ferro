//! Page-rounded Metal memory bill for EmbeddingGemma 2 (header-only: reads zero tensor bodies).

use std::path::Path;

use gpu_rt::scratch::fine_class_of;
use safetensors_mmap::Pack;

use crate::admit::{AdmitOptions, AdmitReport, admit_pack, strip_model_prefix};
use crate::config::{Eg2Config, PoolingConfig};
use crate::error::Result;

/// Metal allocation page granularity (16 KiB).
pub const ROUND: u64 = 16 << 10;

/// Default safety net for text-only EmbeddingGemma 2 (32 MiB).
pub const SAFETY_TEXT: u64 = 32 << 20;

/// Additional safety net when vision or audio towers are enabled (128 MiB).
pub const SAFETY_MULTIMODAL: u64 = 128 << 20;

/// `Ops` BF16 sigmoid lookup table size (`65,536 * 2` bytes = 128 KiB).
const OPS_SIGMOID_TABLE_BYTES: u64 = 131_072;

/// Parameters controlling the memory bill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Eg2BillParams {
    /// Maximum batch size `B` in one forward pass (e.g. `32`).
    pub max_batch: u32,
    /// Maximum sequence length `L` in one forward pass (e.g. `512` or `8192`).
    pub max_seq_len: u32,
    /// Optional cap on total tokens `B * L` in one forward pass (e.g. `8192` covers `B=1,L=8192`
    /// and `B=16,L=512`; `16384` covers `B=32,L=512`). When `None`, uses `max_batch * max_seq_len`.
    pub max_total_tokens: Option<u32>,
    /// Text-only mode skips vision tower weights & scratch.
    pub disable_vision: bool,
    /// Text-only mode skips audio tower weights & scratch.
    pub disable_audio: bool,
}

impl Default for Eg2BillParams {
    fn default() -> Self {
        Self::text_only_8k()
    }
}

impl Eg2BillParams {
    /// Text-only bill covering up to `8,192` tokens per forward pass (`B=1, L=8192` or `B=16, L=512`).
    pub const fn text_only_8k() -> Self {
        Eg2BillParams {
            max_batch: 32,
            max_seq_len: 8192,
            max_total_tokens: Some(8192),
            disable_vision: true,
            disable_audio: true,
        }
    }

    /// Text-only bill covering up to `B=32, L=512` (`16,384` tokens per forward pass).
    pub const fn text_only_batch32_512() -> Self {
        Eg2BillParams {
            max_batch: 32,
            max_seq_len: 512,
            max_total_tokens: Some(16_384),
            disable_vision: true,
            disable_audio: true,
        }
    }

    /// Effective peak token count `N = B * L` billed for ephemeral scratch.
    pub fn peak_tokens(&self) -> u64 {
        let product = u64::from(self.max_batch).saturating_mul(u64::from(self.max_seq_len));
        match self.max_total_tokens {
            Some(cap) => u64::from(cap).min(product).max(1),
            None => product.max(1),
        }
    }
}

/// Page-rounded Metal memory bill for an EmbeddingGemma 2 pack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Eg2Bill {
    /// Unrounded raw bytes of admitted tensors.
    pub raw_weights_bytes: u64,
    /// Page-rounded (16 KiB) device weight buffer bytes (including `Ops` LUT).
    pub weights_bytes: u64,
    /// Ephemeral batch scratch bytes for `(max_batch, max_seq_len)` (reused across all 24 layers).
    pub scratch_bytes: u64,
    /// Load/compile safety margin bytes.
    pub safety_bytes: u64,
    /// Total billed Metal memory (`weights_bytes + scratch_bytes + safety_bytes`).
    pub total_bytes: u64,
    /// Number of Metal weight buffers allocated on the device.
    pub weight_buffers: u64,
}

impl Eg2Bill {
    /// Total billed memory in GiB (`total_bytes / 2^30`).
    pub fn total_gib(&self) -> f64 {
        self.total_bytes as f64 / (1u64 << 30) as f64
    }

    /// Page-rounded weight memory in GiB (`weights_bytes / 2^30`).
    pub fn weights_gib(&self) -> f64 {
        self.weights_bytes as f64 / (1u64 << 30) as f64
    }

    /// Ephemeral scratch memory in GiB (`scratch_bytes / 2^30`).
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

/// Computes the header-only memory bill directly from a pack directory.
pub fn bill_dir(dir: &Path, params: Eg2BillParams) -> Result<(AdmitReport, Eg2Bill)> {
    let config = Eg2Config::from_dir(dir)?;
    let pooling = PoolingConfig::from_dir_optional(dir)?;
    let pack = Pack::open(dir)?;
    let options = AdmitOptions {
        disable_vision: params.disable_vision,
        disable_audio: params.disable_audio,
    };
    let report = admit_pack(&config, pooling, &pack, options)?;
    let bill = compute_bill(&report, &pack, params);
    Ok((report, bill))
}

/// Computes the page-rounded Metal memory bill from an [`AdmitReport`] and opened [`Pack`].
pub fn compute_bill(report: &AdmitReport, pack: &Pack, params: Eg2BillParams) -> Eg2Bill {
    let mut raw_weights_bytes = 0u64;
    let mut weights_bytes = round_page(OPS_SIGMOID_TABLE_BYTES);
    let mut weight_buffers = 1u64; // Ops sigmoid table

    for &id in &report.admitted_tensor_ids {
        let entry = pack.entry(id);
        let len = entry.end - entry.begin;
        raw_weights_bytes += len;
        // `layer_scalar` tensors are read as host `f32` scalars (no device buffer needed).
        let (norm, _) = strip_model_prefix(&entry.name);
        if norm.ends_with(".layer_scalar") {
            continue;
        }
        weights_bytes += round_page(len);
        weight_buffers += 1;
    }

    let scratch_bytes = compute_text_scratch(&report.config, params);
    let safety_bytes = if params.disable_vision && params.disable_audio {
        SAFETY_TEXT
    } else {
        SAFETY_MULTIMODAL
    };
    let total_bytes = weights_bytes + scratch_bytes + safety_bytes;

    Eg2Bill {
        raw_weights_bytes,
        weights_bytes,
        scratch_bytes,
        safety_bytes,
        total_bytes,
        weight_buffers,
    }
}

/// Computes peak ephemeral scratch bytes for the 24-layer text backbone (FP32 activations,
/// reused per-pass scratch views, and per-layer PLE slicing so `[B, L, 24, 512]` is never
/// materialized at once).
fn compute_text_scratch(cfg: &Eg2Config, params: Eg2BillParams) -> u64 {
    let tc = &cfg.text_config;
    let n = params.peak_tokens();
    let b = u64::from(params.max_batch.max(1));
    let h = u64::from(tc.hidden_size);
    let ple_d = u64::from(tc.hidden_size_per_layer_input);
    let max_kv = u64::from(tc.max_kv_dim());
    let wide = u64::from(
        tc.max_q_dim()
            .max(tc.intermediate_size)
            .max(tc.embedding_dim)
            .max(tc.hidden_size_per_layer_input),
    );
    let emb = u64::from(tc.embedding_dim);
    let act_bytes = 4u64; // Elem::F32

    let mut scratch = 0u64;
    let mut add_buf = |bytes: u64| {
        scratch += round_page(fine_class_of(bytes));
    };

    // Host-uploaded input views: ids (U32 [N]), seq_lens (U32 [B]).
    add_buf(n * 4);
    add_buf(b * 4);

    // Persistent across the 24-layer loop (reused per layer without aliasing):
    // - inputs_embeds: F32 [N, H]
    // - x_a, x_b (ping-pong residual): 2 x F32 [N, H]
    // - h_a, h_b (norm/proj temporaries; h_b also holds v_norm when max_kv <= H): 2 x F32 [N, H]
    for _ in 0..5 {
        add_buf(n * h * act_bytes);
    }
    // - wide_a, wide_b (Q/RoPE/attn_out, MLP gate/up, PLE slice/gate, embedding_projection): 2 x F32 [N, wide]
    let _ = ple_d;
    for _ in 0..2 {
        add_buf(n * wide * act_bytes);
    }
    // - kv_a, kv_b (K/V projections & RoPE), plus kv_c only when max_kv > H.
    let kv_bufs = if max_kv > h { 3 } else { 2 };
    for _ in 0..kv_bufs {
        add_buf(n * max_kv * act_bytes);
    }
    // - pooled output: F32 [B, embedding_dim]
    add_buf(b * emb * 4);

    scratch
}
