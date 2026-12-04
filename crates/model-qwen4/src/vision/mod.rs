//! Clean-room Qwen4 (`Qwen4MoeVisionModel`) multimodal vision pipeline:
//! - [`preprocess`]: pure-Rust PNG/WebP/RGB image handling, `smart_resize` to multiples of
//!   `patch_size * spatial_merge_size`, Catmull-Rom bicubic resampling, `(x/255 - 0.5)/0.5`
//!   normalization, temporal frame repeat, and spatial-merge `2×2` block patchification.
//! - [`rope`]: bilinear `pos_embed` interpolation (`align_corners = true`), axial 2D vision RoPE,
//!   and interleaved 3D text mRoPE (`mrope_section = [11, 11, 10]`) position-ID computation.
//! - [`twin`]: FP32 CPU vision reference twin (`VisionTwin`).
//! - [`tower`]: Metal GPU vision tower (`Qwen4VisionTower<B>`) supporting BF16 and MLX affine weights.

pub mod preprocess;
pub mod rope;
pub mod tower;
pub mod twin;

pub use preprocess::{
    DEFAULT_LONGEST_EDGE, DEFAULT_SHORTEST_EDGE, ImagePreprocessConfig, RgbImage, VisionPatches,
    decode_image_bytes, merged_image_tokens, preprocess_rgb, preprocess_rgb_frames, smart_resize,
};
pub use rope::{
    PosEmbedInterp, VisionRopeCosSin, axial_2d_rope_cos_sin, bilinear_pos_embed_interp,
    compute_3d_position_ids, mrope_axis_map,
};
pub use tower::Qwen4VisionTower;
pub use twin::VisionTwin;
