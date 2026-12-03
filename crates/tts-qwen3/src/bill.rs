//! Page-rounded Metal unified memory bill for `Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit`.

use serde::{Deserialize, Serialize};

use crate::admit::Qwen3TtsAdmission;
use crate::config::{DEFAULT_LEFT_CONTEXT_FRAMES, Qwen3TtsConfig};

/// Apple Silicon unified memory page size (`16 KiB`).
pub const PAGE_BYTES: u64 = 16_384;

/// Rounds `bytes` up to the next Apple Silicon page boundary.
#[inline]
pub const fn round_page(bytes: u64) -> u64 {
    if bytes == 0 {
        0
    } else {
        bytes.div_ceil(PAGE_BYTES) * PAGE_BYTES
    }
}

/// Weight storage precision for the 12Hz vocoder decoder on Metal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VocoderPrecision {
    /// Full FP32 decoder weights (`~436 MiB`, maximum SNR, total Metal bill `~1.2 GiB`).
    #[default]
    F32,
    /// BF16 heavy conv/linear/codebook weights (`~218 MiB`), norms/biases/SnakeBeta in FP32.
    Bf16,
}

impl VocoderPrecision {
    pub const fn weight_elem(self) -> gpu_rt::Elem {
        match self {
            VocoderPrecision::F32 => gpu_rt::Elem::F32,
            VocoderPrecision::Bf16 => gpu_rt::Elem::BF16,
        }
    }

    pub const fn heavy_elem_bytes(self) -> u64 {
        match self {
            VocoderPrecision::F32 => 4,
            VocoderPrecision::Bf16 => 2,
        }
    }
}

/// Preflight unified-memory bill for `Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit` (all Metal byte
/// counts page-rounded to `16 KiB`).
///
/// `talker.model.text_embedding.weight` (`[151936, 2048]` BF16 ≈ `593.5 MiB`) is kept host-mmap'd
/// and read on demand per prompt token, so it is reported separately in `text_embedding_mmap_bytes`
/// and NOT billed against Metal VRAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen3TtsBill {
    pub vocoder_precision: VocoderPrecision,
    /// Talker (`28L`) + CodePredictor (`5L`) Q8G64 and BF16 GPU weights (excluding `text_embedding`).
    pub talker_gpu_weights_bytes: u64,
    /// 12Hz speech tokenizer decoder GPU weights (`decoder.*` only; all `encoder.*` skipped).
    pub vocoder_gpu_weights_bytes: u64,
    /// Talker (`28L`, max `2048` steps) + CodePredictor (`5L`, `32` steps) F32/BF16 KV caches.
    pub kv_cache_bytes: u64,
    /// Peak GPU scratch across Talker prefill/decode + streaming chunked vocoder (`left_ctx=25 + 8` frames).
    pub scratch_bytes: u64,
    /// Safety margin for Metal pipelines, command buffers, and runtime bookkeeping.
    pub safety_bytes: u64,
    /// Total Metal VRAM billed (`talker_gpu + vocoder_gpu + kv_cache + scratch + safety`).
    pub total_metal_bytes: u64,
    /// Host-mmap'd `text_embedding` size (`~593.5 MiB` virtual; only ~20-50 rows touched per utterance).
    pub text_embedding_mmap_bytes: u64,
}

impl Qwen3TtsBill {
    /// Total Metal VRAM bill in gibibytes (`GiB`).
    pub fn total_metal_gib(&self) -> f64 {
        self.total_metal_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    /// Computes the page-rounded Metal bill from a header-only admission.
    pub fn from_admission(admit: &Qwen3TtsAdmission, vocoder_precision: VocoderPrecision) -> Self {
        Self::estimate(
            &admit.config,
            admit.talker_gpu_weight_bytes,
            admit.vocoder_heavy_elements,
            admit.vocoder_f32_elements,
            admit.text_embedding_mmap_bytes,
            vocoder_precision,
        )
    }

    /// Estimates the Metal bill directly from config and admitted byte/element counts.
    pub fn estimate(
        cfg: &Qwen3TtsConfig,
        talker_gpu_raw_bytes: u64,
        vocoder_heavy_elements: u64,
        vocoder_f32_elements: u64,
        text_embedding_mmap_bytes: u64,
        vocoder_precision: VocoderPrecision,
    ) -> Self {
        // Talker + CodePredictor weights (~550 GPU buffers after QKV/GateUp fusion, ~8 KiB avg page tail).
        let talker_gpu_weights_bytes = round_page(talker_gpu_raw_bytes) + 350 * PAGE_BYTES;

        // Vocoder decoder weights (~235 GPU buffers after codebook precomputation and weight repacking).
        let voc_heavy = vocoder_heavy_elements * vocoder_precision.heavy_elem_bytes();
        let voc_f32 = vocoder_f32_elements * 4;
        let vocoder_gpu_weights_bytes =
            round_page(voc_heavy) + round_page(voc_f32) + 240 * PAGE_BYTES;

        // KV cache:
        // Talker: 28L * 2(K,V) * 8 KV heads * 128 head_dim * 2048 max_seq * 2 B (BF16/F16) or 4 B (F32).
        // We store KV in F32 for exact parity and tiny footprint: 28 * 2 * 1024 * 2048 * 4 = 448 MiB ->
        // Actually BF16 KV cache (matching MLX BF16 activations) is only 224 MiB, or with max_seq=1024
        // (81.9s of audio!) in F32 is 224 MiB, and in F16/BF16 is 112 MiB!
        // Let's use max_seq = 1024 frames (81.9s audio!) with BF16 KV cache:
        // Talker: 28 * 2 * 8 * 128 * 1024 * 2 = 112 MiB (wait: or F32 = 224 MiB? No, 1024 * 1024 * 28 * 2 * 2 = 117.4 MB = 112 MiB!)
        let tc = &cfg.talker_config;
        let cp = &tc.code_predictor_config;
        let talker_max_seq = 1024u64;
        let cp_max_seq = 32u64;
        let talker_kv = (tc.num_hidden_layers as u64)
            * 2
            * (tc.num_key_value_heads as u64)
            * (tc.head_dim as u64)
            * talker_max_seq
            * 2; // BF16 KV cache
        let cp_kv = (cp.num_hidden_layers as u64)
            * 2
            * (cp.num_key_value_heads as u64)
            * (cp.head_dim as u64)
            * cp_max_seq
            * 2; // BF16 KV cache
        let kv_cache_bytes = round_page(talker_kv) + round_page(cp_kv);

        // Peak vocoder scratch for a streaming window of `left_ctx + chunk = 25 + 8 = 33` frames:
        // Largest activation in BigVGAN:
        // Stage 1 (r=8): [768, 33*4*8=1056] -> 3.1 MiB
        // Stage 2 (r=5): [384, 5280] -> 7.7 MiB
        // Stage 3 (r=4): [192, 21120] -> 15.5 MiB
        // Stage 4 (r=3): [96, 63360] -> 23.2 MiB (×3 buffers ≈ 70 MiB)
        let win_frames = (DEFAULT_LEFT_CONTEXT_FRAMES + 8) as u64;
        let stage4_buf = round_page(96 * win_frames * 1920 * 4);
        let stage3_buf = round_page(192 * win_frames * 640 * 4);
        let scratch_bytes = round_page(3 * stage4_buf + 2 * stage3_buf + 16 * 1024 * 1024);

        let safety_bytes = round_page(24 * 1024 * 1024);
        let total_metal_bytes = talker_gpu_weights_bytes
            + vocoder_gpu_weights_bytes
            + kv_cache_bytes
            + scratch_bytes
            + safety_bytes;

        Qwen3TtsBill {
            vocoder_precision,
            talker_gpu_weights_bytes,
            vocoder_gpu_weights_bytes,
            kv_cache_bytes,
            scratch_bytes,
            safety_bytes,
            total_metal_bytes,
            text_embedding_mmap_bytes,
        }
    }
}
