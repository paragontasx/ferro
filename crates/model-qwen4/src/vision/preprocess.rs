//! Clean-room image preprocessing for `Qwen4MoeVisionModel`:
//! - Pure-Rust PNG and WebP decoding (reusing workspace `png` & `image-webp`; RGB/RGBA inputs from
//!   `serve::media` also cover JPEG seamlessly without duplicating decoders).
//! - `smart_resize` to multiples of `factor = patch_size * spatial_merge_size` within
//!   `[min_pixels, max_pixels]` (`[65536, 16777216]` on `Qwen4-35B-A3B`).
//! - Separable bicubic resampling (Catmull-Rom `a = -0.5`) when `(h, w) != (h_bar, w_bar)`.
//! - Normalization `(x / 255.0 - 0.5) / 0.5` and temporal frame repeat (`temporal_patch_size = 2`).
//! - Patch flattening in `(gt, block_h, block_w, sub_h, sub_w)` spatial-merge block order with
//!   `[C, T_p, P, P]` inside each patch row.

use std::io::Cursor;

use crate::config::VisionConfig;
use crate::error::{Qwen4Error, Result};

/// Default Qwen4 `preprocessor_config.json` `shortest_edge` (`256 * 256 = 65536`).
pub const DEFAULT_SHORTEST_EDGE: u64 = 65_536;
/// Default Qwen4 `preprocessor_config.json` `longest_edge` (`4096 * 4096 = 16777216`).
pub const DEFAULT_LONGEST_EDGE: u64 = 16_777_216;
/// Maximum allowed aspect ratio `max(h, w) / min(h, w)`.
pub const MAX_ASPECT_RATIO: f64 = 200.0;
/// Maximum accepted side length when decoding raw encoded bytes.
pub const MAX_IMAGE_SIDE: u32 = 4096;

/// Decoded RGB8 image (`height × width × 3`, row-major).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbImage {
    pub height: u32,
    pub width: u32,
    pub pixels: Vec<u8>,
}

impl RgbImage {
    /// Constructs a validated RGB8 image from raw row-major RGB bytes.
    pub fn from_rgb(height: u32, width: u32, pixels: Vec<u8>) -> Result<Self> {
        let expected = (height as usize)
            .checked_mul(width as usize)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| Qwen4Error::InvalidInput("image dimensions overflow".into()))?;
        if height == 0 || width == 0 {
            return Err(Qwen4Error::InvalidInput(format!(
                "image dimensions must be positive, got {height}x{width}"
            )));
        }
        if pixels.len() != expected {
            return Err(Qwen4Error::InvalidInput(format!(
                "RGB buffer len {} != {}*{}*3 ({expected})",
                pixels.len(),
                height,
                width
            )));
        }
        Ok(Self {
            height,
            width,
            pixels,
        })
    }

    /// Constructs an RGB8 image from RGBA8 pixels by compositing over a white background
    /// (standard `Image.convert("RGB")` / opaque alpha blend when alpha == 255).
    pub fn from_rgba(height: u32, width: u32, rgba: &[u8]) -> Result<Self> {
        let expected = (height as usize)
            .checked_mul(width as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| Qwen4Error::InvalidInput("RGBA dimensions overflow".into()))?;
        if height == 0 || width == 0 {
            return Err(Qwen4Error::InvalidInput(format!(
                "image dimensions must be positive, got {height}x{width}"
            )));
        }
        if rgba.len() != expected {
            return Err(Qwen4Error::InvalidInput(format!(
                "RGBA buffer len {} != {}*{}*4 ({expected})",
                rgba.len(),
                height,
                width
            )));
        }
        let mut pixels = Vec::with_capacity(height as usize * width as usize * 3);
        for px in rgba.as_chunks::<4>().0 {
            let a = u32::from(px[3]);
            if a == 255 {
                pixels.extend_from_slice(&px[..3]);
            } else {
                let inv = 255 - a;
                for &c in &px[..3] {
                    pixels.push(((u32::from(c) * a + 255 * inv + 127) / 255) as u8);
                }
            }
        }
        Ok(Self {
            height,
            width,
            pixels,
        })
    }
}

/// Preprocessing bounds derived from [`VisionConfig`] and `preprocessor_config.json`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImagePreprocessConfig {
    pub patch_size: u32,
    pub temporal_patch_size: u32,
    pub spatial_merge_size: u32,
    pub min_pixels: u64,
    pub max_pixels: u64,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl ImagePreprocessConfig {
    /// Builds preprocessing parameters for `vc`.
    ///
    /// Full-scale `Qwen4-35B-A3B` (`patch_size == 16`, `spatial_merge_size == 2`) uses the exact
    /// verified `shortest_edge = 65536` / `longest_edge = 16777216` bounds; compact synthetic toy
    /// configs (`patch_size < 16`) use `min_pixels = factor^2` so tiny test images stay tiny.
    pub fn from_vision_config(vc: &VisionConfig) -> Self {
        let factor = u64::from(vc.factor());
        let min_pixels = if vc.patch_size >= 16 && vc.spatial_merge_size >= 2 {
            DEFAULT_SHORTEST_EDGE
        } else {
            factor * factor
        };
        Self {
            patch_size: vc.patch_size,
            temporal_patch_size: vc.temporal_patch_size,
            spatial_merge_size: vc.spatial_merge_size,
            min_pixels,
            max_pixels: DEFAULT_LONGEST_EDGE,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
        }
    }

    pub const fn factor(&self) -> u32 {
        self.patch_size * self.spatial_merge_size
    }
}

/// Preprocessed, spatial-merge-ordered patches ready for [`super::VisionTwin`] or
/// [`super::Qwen4VisionTower`].
#[derive(Clone, Debug, PartialEq)]
pub struct VisionPatches {
    /// `[grid_t, grid_h, grid_w]` in raw patch units (`grid_h` and `grid_w` are multiples of
    /// `spatial_merge_size`).
    pub grid_thw: [u32; 3],
    /// Resized image height and width in pixels.
    pub resized_hw: (u32, u32),
    /// Flattened patch input dimension `3 * temporal_patch_size * patch_size * patch_size`.
    pub patch_dim: usize,
    /// Row-major FP32 patch matrix `[num_patches, patch_dim]` in `(gt, bh, bw, sh, sw)` order.
    pub patches: Vec<f32>,
}

impl VisionPatches {
    /// Total raw patches `grid_t * grid_h * grid_w`.
    pub const fn num_patches(&self) -> u32 {
        self.grid_thw[0] * self.grid_thw[1] * self.grid_thw[2]
    }

    /// Number of merged vision tokens emitted into the text backbone:
    /// `grid_t * (grid_h / merge) * (grid_w / merge)`.
    pub const fn num_merged_tokens(&self, spatial_merge_size: u32) -> u32 {
        self.grid_thw[0]
            * (self.grid_thw[1] / spatial_merge_size)
            * (self.grid_thw[2] / spatial_merge_size)
    }
}

/// Computes target `(h_bar, w_bar)` resized dimensions matching `Qwen2VLImageProcessor`
/// `smart_resize`:
/// 1. Both sides are multiples of `factor = patch_size * spatial_merge_size`.
/// 2. Total pixels `h_bar * w_bar` lie within `[min_pixels, max_pixels]`.
/// 3. Aspect ratio stays close to the input (`<= 200:1`).
pub fn smart_resize(
    height: u32,
    width: u32,
    factor: u32,
    min_pixels: u64,
    max_pixels: u64,
) -> Result<(u32, u32)> {
    if height == 0 || width == 0 || factor == 0 {
        return Err(Qwen4Error::InvalidInput(format!(
            "smart_resize requires positive height={height}, width={width}, factor={factor}"
        )));
    }
    let h = f64::from(height);
    let w = f64::from(width);
    if h.max(w) / h.min(w) > MAX_ASPECT_RATIO {
        return Err(Qwen4Error::InvalidInput(format!(
            "image aspect ratio {height}x{width} exceeds {MAX_ASPECT_RATIO}:1"
        )));
    }
    let f = f64::from(factor);
    let mut h_bar = ((h / f).round().max(1.0) as u64) * u64::from(factor);
    let mut w_bar = ((w / f).round().max(1.0) as u64) * u64::from(factor);

    if h_bar * w_bar > max_pixels {
        let beta = ((h * w) / (max_pixels as f64)).sqrt();
        h_bar = ((h / beta / f).floor().max(1.0) as u64) * u64::from(factor);
        w_bar = ((w / beta / f).floor().max(1.0) as u64) * u64::from(factor);
    } else if h_bar * w_bar < min_pixels {
        let beta = ((min_pixels as f64) / (h * w)).sqrt();
        h_bar = ((h * beta / f).ceil().max(1.0) as u64) * u64::from(factor);
        w_bar = ((w * beta / f).ceil().max(1.0) as u64) * u64::from(factor);
    }

    let h_u32 = u32::try_from(h_bar)
        .map_err(|_| Qwen4Error::InvalidInput("smart_resize height overflow".into()))?;
    let w_u32 = u32::try_from(w_bar)
        .map_err(|_| Qwen4Error::InvalidInput("smart_resize width overflow".into()))?;
    Ok((h_u32, w_u32))
}

/// Computes the exact number of merged LLM tokens (`<|image_pad|>` count) that a single
/// `height × width` image produces under `vc`.
pub fn merged_image_tokens(height: u32, width: u32, vc: &VisionConfig) -> Result<u32> {
    let pcfg = ImagePreprocessConfig::from_vision_config(vc);
    let (h_bar, w_bar) = smart_resize(
        height,
        width,
        pcfg.factor(),
        pcfg.min_pixels,
        pcfg.max_pixels,
    )?;
    Ok((h_bar / pcfg.factor()) * (w_bar / pcfg.factor()))
}

/// Decodes raw PNG or WebP image bytes into an [`RgbImage`] in pure Rust.
pub fn decode_image_bytes(bytes: &[u8]) -> Result<RgbImage> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        decode_png(bytes)
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        decode_webp(bytes)
    } else {
        Err(Qwen4Error::InvalidInput(
            "unsupported image bytes (expected PNG or WebP; pass decoded RGB for JPEG)".into(),
        ))
    }
}

fn decode_png(bytes: &[u8]) -> Result<RgbImage> {
    let limits = png::Limits {
        bytes: (MAX_IMAGE_SIDE as usize * MAX_IMAGE_SIDE as usize * 8) + (64 << 20),
    };
    let mut dec = png::Decoder::new_with_limits(Cursor::new(bytes), limits);
    dec.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    dec.set_ignore_text_chunk(true);
    let mut reader = dec
        .read_info()
        .map_err(|e| Qwen4Error::InvalidInput(format!("PNG header error: {e}")))?;
    let info = reader.info();
    if info.height == 0
        || info.width == 0
        || info.height > MAX_IMAGE_SIDE
        || info.width > MAX_IMAGE_SIDE
    {
        return Err(Qwen4Error::InvalidInput(format!(
            "PNG dimensions {}x{} outside 1..={MAX_IMAGE_SIDE}",
            info.height, info.width
        )));
    }
    let out_size = reader
        .output_buffer_size()
        .ok_or_else(|| Qwen4Error::InvalidInput("PNG output buffer overflow".into()))?;
    let mut buf = vec![0u8; out_size];
    let frame = reader
        .next_frame(&mut buf)
        .map_err(|e| Qwen4Error::InvalidInput(format!("PNG decode error: {e}")))?;
    let h = frame.height;
    let w = frame.width;
    let data = &buf[..frame.buffer_size()];
    match frame.color_type {
        png::ColorType::Rgb => RgbImage::from_rgb(h, w, data.to_vec()),
        png::ColorType::Rgba => RgbImage::from_rgba(h, w, data),
        png::ColorType::Grayscale => {
            let mut rgb = Vec::with_capacity(h as usize * w as usize * 3);
            for &g in data {
                rgb.extend_from_slice(&[g, g, g]);
            }
            RgbImage::from_rgb(h, w, rgb)
        }
        png::ColorType::GrayscaleAlpha => {
            let mut rgba = Vec::with_capacity(h as usize * w as usize * 4);
            for ga in data.as_chunks::<2>().0 {
                rgba.extend_from_slice(&[ga[0], ga[0], ga[0], ga[1]]);
            }
            RgbImage::from_rgba(h, w, &rgba)
        }
        other => Err(Qwen4Error::InvalidInput(format!(
            "unsupported expanded PNG color type {other:?}"
        ))),
    }
}

fn decode_webp(bytes: &[u8]) -> Result<RgbImage> {
    let mut dec = image_webp::WebPDecoder::new(Cursor::new(bytes))
        .map_err(|e| Qwen4Error::InvalidInput(format!("WebP decode error: {e}")))?;
    let (w, h) = dec.dimensions();
    if h == 0 || w == 0 || h > MAX_IMAGE_SIDE || w > MAX_IMAGE_SIDE {
        return Err(Qwen4Error::InvalidInput(format!(
            "WebP dimensions {h}x{w} outside 1..={MAX_IMAGE_SIDE}"
        )));
    }
    let out_size = dec
        .output_buffer_size()
        .ok_or_else(|| Qwen4Error::InvalidInput("WebP output buffer overflow".into()))?;
    let mut buf = vec![0u8; out_size];
    dec.read_image(&mut buf)
        .map_err(|e| Qwen4Error::InvalidInput(format!("WebP decode error: {e}")))?;
    if dec.has_alpha() {
        RgbImage::from_rgba(h, w, &buf)
    } else {
        RgbImage::from_rgb(h, w, buf)
    }
}

/// Catmull-Rom / Keys bicubic filter kernel (`a = -0.5`).
#[inline]
fn cubic_weight(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1.0 {
        ((1.5 * ax - 2.5) * ax) * ax + 1.0
    } else if ax < 2.0 {
        ((-0.5 * ax + 2.5) * ax - 4.0) * ax + 2.0
    } else {
        0.0
    }
}

/// Separable bicubic resize of row-major RGB8 `[src_h, src_w, 3]` -> FP32 `[dst_h, dst_w, 3]` in `[0, 1]`.
fn resize_rgb_to_f32_unit(rgb: &RgbImage, dst_h: u32, dst_w: u32) -> Vec<f32> {
    let src_h = rgb.height as usize;
    let src_w = rgb.width as usize;
    let dh = dst_h as usize;
    let dw = dst_w as usize;
    let inv255 = 1.0f32 / 255.0f32;

    if src_h == dh && src_w == dw {
        return rgb.pixels.iter().map(|&b| f32::from(b) * inv255).collect();
    }

    // Horizontal pass: [src_h, src_w, 3] -> [src_h, dst_w, 3]
    let scale_x = src_w as f64 / dw as f64;
    let support_x = if scale_x > 1.0 { 2.0 * scale_x } else { 2.0 };
    let inv_scale_x = if scale_x > 1.0 { 1.0 / scale_x } else { 1.0 };

    let mut x_taps: Vec<(usize, Vec<f64>)> = Vec::with_capacity(dw);
    for dx in 0..dw {
        let center = (dx as f64 + 0.5) * scale_x - 0.5;
        let left = (center - support_x).floor() as isize;
        let right = (center + support_x).ceil() as isize;
        let lo = left.max(0) as usize;
        let hi = (right.min(src_w as isize - 1)).max(0) as usize;
        let mut ws = Vec::with_capacity(hi - lo + 1);
        let mut sum = 0.0;
        for sx in lo..=hi {
            let w = cubic_weight((sx as f64 - center) * inv_scale_x);
            ws.push(w);
            sum += w;
        }
        if sum.abs() > 1e-12 {
            for w in &mut ws {
                *w /= sum;
            }
        }
        x_taps.push((lo, ws));
    }

    let mut tmp = vec![0.0f64; src_h * dw * 3];
    for sy in 0..src_h {
        let src_row = &rgb.pixels[sy * src_w * 3..(sy + 1) * src_w * 3];
        let tmp_row = &mut tmp[sy * dw * 3..(sy + 1) * dw * 3];
        for (dx, (lo, ws)) in x_taps.iter().enumerate() {
            let mut acc = [0.0f64; 3];
            for (k, &w) in ws.iter().enumerate() {
                let base = (lo + k) * 3;
                acc[0] += f64::from(src_row[base]) * w;
                acc[1] += f64::from(src_row[base + 1]) * w;
                acc[2] += f64::from(src_row[base + 2]) * w;
            }
            let out_base = dx * 3;
            tmp_row[out_base] = acc[0];
            tmp_row[out_base + 1] = acc[1];
            tmp_row[out_base + 2] = acc[2];
        }
    }

    // Vertical pass: [src_h, dst_w, 3] -> [dst_h, dst_w, 3]
    let scale_y = src_h as f64 / dh as f64;
    let support_y = if scale_y > 1.0 { 2.0 * scale_y } else { 2.0 };
    let inv_scale_y = if scale_y > 1.0 { 1.0 / scale_y } else { 1.0 };

    let mut out = vec![0.0f32; dh * dw * 3];
    for dy in 0..dh {
        let center = (dy as f64 + 0.5) * scale_y - 0.5;
        let left = (center - support_y).floor() as isize;
        let right = (center + support_y).ceil() as isize;
        let lo = left.max(0) as usize;
        let hi = (right.min(src_h as isize - 1)).max(0) as usize;
        let mut ws = Vec::with_capacity(hi - lo + 1);
        let mut sum = 0.0;
        for sy in lo..=hi {
            let w = cubic_weight((sy as f64 - center) * inv_scale_y);
            ws.push(w);
            sum += w;
        }
        if sum.abs() > 1e-12 {
            for w in &mut ws {
                *w /= sum;
            }
        }
        let dst_row = &mut out[dy * dw * 3..(dy + 1) * dw * 3];
        for dx in 0..dw {
            let mut acc = [0.0f64; 3];
            for (k, &w) in ws.iter().enumerate() {
                let base = ((lo + k) * dw + dx) * 3;
                acc[0] += tmp[base] * w;
                acc[1] += tmp[base + 1] * w;
                acc[2] += tmp[base + 2] * w;
            }
            let out_base = dx * 3;
            dst_row[out_base] = (acc[0].clamp(0.0, 255.0) as f32) * inv255;
            dst_row[out_base + 1] = (acc[1].clamp(0.0, 255.0) as f32) * inv255;
            dst_row[out_base + 2] = (acc[2].clamp(0.0, 255.0) as f32) * inv255;
        }
    }
    out
}

/// Preprocesses a single [`RgbImage`] into spatial-merge-ordered patches matching `vc`.
pub fn preprocess_rgb(rgb: &RgbImage, vc: &VisionConfig) -> Result<VisionPatches> {
    let pcfg = ImagePreprocessConfig::from_vision_config(vc);
    preprocess_rgb_frames(std::slice::from_ref(rgb), &pcfg)
}

/// Preprocesses one or more RGB frames (1 frame = image repeated `temporal_patch_size` times;
/// `F` frames = video padded with last frame to a multiple of `temporal_patch_size`) into
/// spatial-merge-ordered patches `[N_patches, 3 * temporal_patch_size * patch_size * patch_size]`.
pub fn preprocess_rgb_frames(
    frames: &[RgbImage],
    cfg: &ImagePreprocessConfig,
) -> Result<VisionPatches> {
    if frames.is_empty() {
        return Err(Qwen4Error::InvalidInput(
            "preprocess_rgb_frames requires at least 1 frame".into(),
        ));
    }
    let h0 = frames[0].height;
    let w0 = frames[0].width;
    for (i, f) in frames.iter().enumerate().skip(1) {
        if f.height != h0 || f.width != w0 {
            return Err(Qwen4Error::InvalidInput(format!(
                "video frame {i} size {}x{} disagrees with frame 0 ({h0}x{w0})",
                f.height, f.width
            )));
        }
    }

    let factor = cfg.factor();
    let (h_bar, w_bar) = smart_resize(h0, w0, factor, cfg.min_pixels, cfg.max_pixels)?;
    let tp = cfg.temporal_patch_size as usize;
    let ps = cfg.patch_size as usize;
    let m = cfg.spatial_merge_size as usize;

    // Resize & normalize each unique frame into [H_bar, W_bar, 3].
    let mut norm_frames: Vec<Vec<f32>> = Vec::with_capacity(frames.len());
    for frame in frames {
        let mut unit = resize_rgb_to_f32_unit(frame, h_bar, w_bar);
        for px in unit.as_chunks_mut::<3>().0 {
            px[0] = (px[0] - cfg.mean[0]) / cfg.std[0];
            px[1] = (px[1] - cfg.mean[1]) / cfg.std[1];
            px[2] = (px[2] - cfg.mean[2]) / cfg.std[2];
        }
        norm_frames.push(unit);
    }

    // Pad last frame so total frames is a positive multiple of `temporal_patch_size`.
    let rem = norm_frames.len() % tp;
    if rem != 0 {
        let pad = tp - rem;
        let last = norm_frames.last().expect("non-empty").clone();
        for _ in 0..pad {
            norm_frames.push(last.clone());
        }
    }

    let grid_t = norm_frames.len() / tp;
    let grid_h = h_bar as usize / ps;
    let grid_w = w_bar as usize / ps;
    let mh = grid_h / m;
    let mw = grid_w / m;
    let num_patches = grid_t * grid_h * grid_w;
    let patch_dim = 3 * tp * ps * ps;
    let wb = w_bar as usize;

    let mut patches = Vec::with_capacity(num_patches * patch_dim);

    // Emit in exact (gt, block_h, block_w, sub_h, sub_w) order; within each patch emit [c, ti, py, px].
    for gt in 0..grid_t {
        for bh in 0..mh {
            for bw in 0..mw {
                for sh in 0..m {
                    for sw in 0..m {
                        let gh = bh * m + sh;
                        let gw = bw * m + sw;
                        let y0 = gh * ps;
                        let x0 = gw * ps;
                        for c in 0..3 {
                            for ti in 0..tp {
                                let frame = &norm_frames[gt * tp + ti];
                                for py in 0..ps {
                                    let row_base = (y0 + py) * wb;
                                    for px in 0..ps {
                                        patches.push(frame[(row_base + x0 + px) * 3 + c]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(VisionPatches {
        grid_thw: [grid_t as u32, grid_h as u32, grid_w as u32],
        resized_hw: (h_bar, w_bar),
        patch_dim,
        patches,
    })
}
