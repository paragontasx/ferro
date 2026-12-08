//! Page-rounded memory bill for Fish Audio Drama 3.

/// Apple Silicon Metal page alignment (`16 KiB`).
pub const PAGE_BYTES: u64 = 16 * 1024;

#[inline]
pub const fn round_page(bytes: u64) -> u64 {
    bytes.div_ceil(PAGE_BYTES) * PAGE_BYTES
}

/// Breakdown of resident GPU memory vs host-mmap / lazy memory for a Drama 3 pack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Drama3Bill {
    /// Resident GPU dense backbone projections + norms + routers + semantic head + semantic embeddings.
    pub backbone_dense_bytes: u64,
    /// Resident GPU routed MoE experts (EXL3 `trellis+suh+svh+meta` or MLX 3-bit `switch_mlp`).
    pub routed_experts_bytes: u64,
    /// Resident GPU 13-block Audio MTP Tower + 9 codebook heads + codebook embeddings.
    pub tower_bytes: u64,
    /// Resident GPU Fish S1 DAC causal decoder (`decoder.*` + `quantizer.post_module` + `upsample` + codebooks).
    pub dac_decoder_bytes: u64,
    /// Persistent runtime state (30 DeltaNet conv+SSM + 10 backbone KV + 13 tower KV + scratch + 4-voice cache).
    pub runtime_state_bytes: u64,
    /// Host-mmap'd full `embed_tokens` (`~1.03 GB`, NOT pinned in GPU RAM).
    pub host_mmap_embed_bytes: u64,
    /// Lazy Fish DAC encoder (`encoder.*` + `quantizer.pre_module` + `downsample`, loaded only on cold voice miss).
    pub lazy_dac_encoder_bytes: u64,
}

impl Drama3Bill {
    /// Total steady-state live GPU bytes.
    pub const fn live_gpu_bytes(&self) -> u64 {
        self.backbone_dense_bytes
            + self.routed_experts_bytes
            + self.tower_bytes
            + self.dac_decoder_bytes
            + self.runtime_state_bytes
    }

    pub fn live_gpu_gib(&self) -> f64 {
        self.live_gpu_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
    }

    pub fn live_gpu_gb(&self) -> f64 {
        self.live_gpu_bytes() as f64 / 1e9
    }
}
