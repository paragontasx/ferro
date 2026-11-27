//! Vision: host preprocessing and the tower that turns one image into its image-token rows.
//!
//! - [`preprocess`]: bytes → RGB (Pillow's decode) → padded, normalised pixels; the limits of EI-D13.
//! - [`twin`]: the FP64 CPU tower, the oracle.
//! - [`tower`]: the GPU tower in the prefill (GEMM) phase, row tiles and key-tiled attention ([`embed`], [`rope`],
//!   [`layer`], [`merger`] hold its kernels).
//!
//! The media seam (T15) calls [`load`] on the decoded data-URL bytes, then [`VisionTower::encode`] with one
//! [`VisionScratch`] sized by [`VisionScratch::for_max_image`].

pub mod embed;
mod jpeg;
pub mod layer;
pub mod merger;
pub mod preprocess;
pub mod rope;
pub mod tower;
pub mod twin;

pub use preprocess::{
    BLOCK, Format, ImageError, MAX_SIDE, Pixels, Rgb, check_size, decode, image_tokens, load,
    preprocess, sniff,
};
pub use tower::{BiasedLinear, GpuTrace, Tiles, VisionScratch, VisionTower, tower_rows};

/// Checkpoint / pack names of the tower (`model.visual.*`; mlx-lm renames them, the engine does not).
pub mod names {
    pub const PATCH: &str = "model.visual.backbone.embeddings.patch_embedding";
    pub const POS: &str = "model.visual.backbone.embeddings.position_embedding";
    pub const CLS: &str = "model.visual.backbone.embeddings.class_embedding";
    pub const CLS_POS: &str = "model.visual.backbone.embeddings.cls_position_embedding";
    pub const LN_PRE: &str = "model.visual.backbone.ln_pre";
    pub const PROJ_IN: &str = "model.visual.proj_in";
    pub const PROJ_OUT: &str = "model.visual.proj_out";

    /// `model.visual.backbone.layers.{i}`.
    pub fn layer(i: u32) -> String {
        format!("model.visual.backbone.layers.{i}")
    }
}
