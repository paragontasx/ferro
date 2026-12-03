//! Weight precision enum and page-rounded preflight memory bill for Kokoro-82M.

use serde::{Deserialize, Serialize};

use crate::admit::KokoroAdmission;
use crate::config::KokoroConfig;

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

/// Weight storage precision for [`crate::KokoroEngine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KokoroPrecision {
    /// Keep all neural weights in FP32 (`~312 MiB` weights, `~0.52 GiB` total billed).
    F32,
    /// Store heavy conv/linear/LSTM/embedding weights in BF16 (`~156 MiB`) while keeping norms,
    /// biases, style embeddings, alphas, and ISTFT math in FP32 (`~0.36 GiB` total billed).
    Bf16,
}

impl KokoroPrecision {
    /// Returns the element type used for heavy weight matrices/kernels.
    pub const fn weight_elem(self) -> gpu_rt::Elem {
        match self {
            KokoroPrecision::F32 => gpu_rt::Elem::F32,
            KokoroPrecision::Bf16 => gpu_rt::Elem::BF16,
        }
    }

    /// Bytes per heavy weight element.
    pub const fn heavy_elem_bytes(self) -> u64 {
        match self {
            KokoroPrecision::F32 => 4,
            KokoroPrecision::Bf16 => 2,
        }
    }
}

/// Preflight unified-memory bill for Kokoro-82M (all byte counts page-rounded to 16 KiB).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KokoroBill {
    pub precision: KokoroPrecision,
    /// Folded GPU weight buffers (heavy weights in `precision`, norms/biases/alphas in F32).
    pub weights_bytes: u64,
    /// Host voice pack cache (`54` packs × `[510, 256]` F32 ≈ `28 MiB`).
    pub voices_bytes: u64,
    /// Peak GPU + host synthesis scratch for a full max-length utterance.
    pub scratch_bytes: u64,
    /// Safety margin (pipeline state, Metal command buffers, small temporaries).
    pub safety_bytes: u64,
    /// Grand total billed (`weights + voices + scratch + safety`).
    pub total_bytes: u64,
}

impl KokoroBill {
    /// Total memory bill in gibibytes (`GiB`).
    pub fn total_gib(&self) -> f64 {
        self.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    /// Computes the page-rounded preflight memory bill from a header-only admission.
    pub fn from_admission(admit: &KokoroAdmission, precision: KokoroPrecision) -> Self {
        Self::estimate(
            &admit.config,
            admit.folded_heavy_elements,
            admit.folded_f32_elements,
            admit.voice_pack_bytes,
            precision,
        )
    }

    /// Computes the page-rounded memory bill from tensor element counts and voice pack bytes.
    pub fn estimate(
        cfg: &KokoroConfig,
        heavy_elements: u64,
        f32_elements: u64,
        voice_pack_bytes: u64,
        precision: KokoroPrecision,
    ) -> Self {
        let heavy_bytes = heavy_elements * precision.heavy_elem_bytes();
        let f32_bytes = f32_elements * 4;
        // Account for per-tensor page alignment overhead across ~340 folded weight tensors.
        let weights_bytes = round_page(heavy_bytes) + round_page(f32_bytes) + 340 * PAGE_BYTES;

        let voices_bytes = round_page(voice_pack_bytes);

        // Peak synthesis scratch for a long utterance (up to T = 512 dur frames -> 1024 F0 frames):
        // - Stage 1 upsample: [C1, 20*T] = [256, 10240] F32 (~10 MiB) × 4 buffers
        // - Stage 2 upsample: [C2, 120*T + 1] = [128, 61441] F32 (~30 MiB) × 4 buffers
        // - STFT / audio buffers (~8 MiB)
        let t_max = 512u64;
        let c0 = cfg.istftnet.upsample_initial_channel as u64;
        let c1 = c0 / 2;
        let c2 = c0 / 4;
        let r0 = cfg.istftnet.upsample_rates[0] as u64;
        let r1 = cfg.istftnet.upsample_rates[1] as u64;
        let t1 = 2 * t_max * r0;
        let t2 = t1 * r1 + 1;
        let stage1_buf = round_page(c1 * t1 * 4);
        let stage2_buf = round_page(c2 * t2 * 4);
        let scratch_bytes = round_page(4 * stage1_buf + 4 * stage2_buf + 8 * 1024 * 1024);

        // 16 MiB safety margin for Metal pipelines, command buffers, and runtime overhead.
        let safety_bytes = round_page(16 * 1024 * 1024);
        let total_bytes = weights_bytes + voices_bytes + scratch_bytes + safety_bytes;

        KokoroBill {
            precision,
            weights_bytes,
            voices_bytes,
            scratch_bytes,
            safety_bytes,
            total_bytes,
        }
    }
}
