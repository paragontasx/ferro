//! Image preprocessing on the host: bytes → RGB as Pillow gives it to the reference
//! processor → padded, normalised pixels. Byte-equal to mlx-lm `Processor.load_image` + `preprocess_image` on every
//! fixture of `fixtures/inkling2/vision` (`tests/vision_preprocess.rs`).
//!
//! Decoders, all pure Rust (the binary stays one static file linking only system libraries): PNG by the `png` crate
//! (raw samples; Pillow's conversions are applied here), WebP by `image-webp` (its lossy "fancy" upsampling equals
//! libwebp's), JPEG by [`super::jpeg`] (libjpeg-turbo's integer arithmetic). EXIF orientation is not applied, ICC
//! profiles and gamma are ignored: Pillow's `Image.open` does neither.
//!
//! Pillow's rules kept on purpose, because the reference sees them: 16-bit samples keep their high byte, except 16-bit
//! grey, which is clipped to 255; a tRNS value is compared with Pillow's sample (the scaled one at 1, 2 and 4 bits, the
//! clipped one for 16-bit grey, the high bytes for 16-bit RGB), and at 1 bit the value is first scaled to 0 / 255. Animated PNG and WebP
//! are refused by name (which frame the reference would see is not part of the contract).

use std::fmt;
use std::io::Cursor;

/// Pixels per merge block: `native_patch_size × adapter_merge_size` (20 × 2).
pub const BLOCK: u32 = 40;
/// Largest side accepted (EI-D13; the card's upper bound).
pub const MAX_SIDE: u32 = 4096;
/// The padding value on the 0–255 scale (the reference's).
pub const PAD: f32 = -1.0;

/// The checkerboard behind transparent pixels: 8 px squares, 204 on even squares, 153 on odd.
pub const CHECKER: (u32, i32, i32) = (8, 204, 153);

/// An encoded image's format, from its first bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Png,
    Jpeg,
    Webp,
}

impl fmt::Display for Format {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Format::Png => "PNG",
            Format::Jpeg => "JPEG",
            Format::Webp => "WebP",
        })
    }
}

/// Every refusal names its cause; T15 maps them to HTTP 400.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ImageError {
    #[error("image: not PNG, JPEG or WebP")]
    UnknownFormat,
    #[error("image: {height} x {width} px; each side must be 1..={MAX_SIDE} px")]
    Size { height: u32, width: u32 },
    #[error("image: {format} {what} is not supported")]
    Unsupported { format: Format, what: String },
    #[error("image: bad {format} data: {why}")]
    Decode { format: Format, why: String },
}

/// Decoded pixels as the reference's `load_image` returns them: `[height][width][3]` u8.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rgb {
    pub height: u32,
    pub width: u32,
    pub data: Vec<u8>,
}

/// The tower's input: `[3][rows·40][cols·40]` F32, as `preprocess_image` returns it.
#[derive(Clone, Debug, PartialEq)]
pub struct Pixels {
    /// Merge blocks down and across; the image costs `rows × cols` tokens.
    pub rows: u32,
    pub cols: u32,
    /// The image's own size (before padding).
    pub height: u32,
    pub width: u32,
    pub data: Vec<f32>,
}

impl Pixels {
    pub fn tokens(&self) -> u32 {
        self.rows * self.cols
    }

    /// Padded height and width.
    pub fn padded(&self) -> (u32, u32) {
        (self.rows * BLOCK, self.cols * BLOCK)
    }
}

/// Image tokens of an `height × width` image: `⌈H/40⌉ · ⌈W/40⌉` (1024 × 1024 → 676; 4096 × 4096 → 10,609).
pub fn image_tokens(height: u32, width: u32) -> u32 {
    height.div_ceil(BLOCK) * width.div_ceil(BLOCK)
}

/// The size limits of EI-D13, by name.
pub fn check_size(height: u32, width: u32) -> Result<(), ImageError> {
    if (1..=MAX_SIDE).contains(&height) && (1..=MAX_SIDE).contains(&width) {
        Ok(())
    } else {
        Err(ImageError::Size { height, width })
    }
}

/// The format of `bytes` from its signature.
pub fn sniff(bytes: &[u8]) -> Option<Format> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some(Format::Png)
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some(Format::Jpeg)
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some(Format::Webp)
    } else {
        None
    }
}

/// Bytes → padded, normalised pixels: [`decode`] then [`preprocess`].
pub fn load(bytes: &[u8]) -> Result<Pixels, ImageError> {
    Ok(preprocess(&decode(bytes)?))
}

/// Bytes → RGB as the reference's `load_image` (Pillow decode; transparency composited on the checkerboard).
/// The size limits are checked from the header, before the pixels are decoded.
pub fn decode(bytes: &[u8]) -> Result<Rgb, ImageError> {
    let rgb = match sniff(bytes).ok_or(ImageError::UnknownFormat)? {
        Format::Png => png(bytes)?,
        Format::Jpeg => {
            let (height, width, data) = super::jpeg::decode(bytes)?;
            Rgb {
                height,
                width,
                data,
            }
        }
        Format::Webp => webp(bytes)?,
    };
    check_size(rgb.height, rgb.width)?;
    Ok(rgb)
}

/// RGBA → RGB on the gray checkerboard: `(rgb·a + bg·(255 − a) + 127) // 255` per channel (the reference's
/// `_composite_alpha`).
pub fn composite(rgba: &[u8], height: u32, width: u32) -> Rgb {
    let (sq, even, odd) = CHECKER;
    let mut data = Vec::with_capacity(height as usize * width as usize * 3);
    for y in 0..height {
        for x in 0..width {
            let p = &rgba[(y as usize * width as usize + x as usize) * 4..][..4];
            let bg = if (x / sq + y / sq).is_multiple_of(2) {
                even
            } else {
                odd
            };
            let a = i32::from(p[3]);
            for &c in &p[..3] {
                data.push(((i32::from(c) * a + bg * (255 - a) + 127) / 255) as u8);
            }
        }
    }
    Rgb {
        height,
        width,
        data,
    }
}

/// RGB → the tower's input: padded right and bottom to multiples of 40 px with −1, then `(x · f32(1/255) − 0.5) / 0.5`
/// in F32, channel-major. Every step is the reference's F32 operation in its order, so the bytes are equal.
pub fn preprocess(rgb: &Rgb) -> Pixels {
    let (h, w) = (rgb.height, rgb.width);
    let (rows, cols) = (h.div_ceil(BLOCK), w.div_ceil(BLOCK));
    let (ph, pw) = ((rows * BLOCK) as usize, (cols * BLOCK) as usize);
    let inv = (1.0f64 / 255.0) as f32;
    let norm = |x: f32| (x * inv - 0.5f32) / 0.5f32;
    let pad = norm(PAD);
    let mut data = vec![pad; 3 * ph * pw];
    for y in 0..h as usize {
        for x in 0..w as usize {
            for c in 0..3 {
                data[(c * ph + y) * pw + x] =
                    norm(f32::from(rgb.data[(y * w as usize + x) * 3 + c]));
            }
        }
    }
    Pixels {
        rows,
        cols,
        height: h,
        width: w,
        data,
    }
}

fn png_bad(e: impl fmt::Display) -> ImageError {
    ImageError::Decode {
        format: Format::Png,
        why: e.to_string(),
    }
}

fn png(bytes: &[u8]) -> Result<Rgb, ImageError> {
    use png::ColorType;
    // The largest accepted image at 16-bit RGBA, plus room for the decoder's own buffers.
    let limits = png::Limits {
        bytes: (MAX_SIDE as usize * MAX_SIDE as usize * 8) + (64 << 20),
    };
    let mut dec = png::Decoder::new_with_limits(Cursor::new(bytes), limits);
    dec.set_transformations(png::Transformations::IDENTITY);
    dec.set_ignore_text_chunk(true);
    let mut reader = dec.read_info().map_err(png_bad)?;
    let info = reader.info();
    check_size(info.height, info.width)?;
    if info.animation_control.is_some() {
        return Err(ImageError::Unsupported {
            format: Format::Png,
            what: "animated PNG (APNG)".into(),
        });
    }
    let (ct, depth) = (info.color_type, info.bit_depth);
    let trns: Option<Vec<u8>> = info.trns.as_ref().map(|t| t.to_vec());
    let palette: Option<Vec<u8>> = info.palette.as_ref().map(|p| p.to_vec());
    let size = reader
        .output_buffer_size()
        .ok_or_else(|| png_bad("image too large"))?;
    let mut buf = vec![0u8; size];
    let out = reader.next_frame(&mut buf).map_err(png_bad)?;
    let (w, h) = (out.width as usize, out.height as usize);
    let line = out.line_size;
    let bits = depth as u8 as usize;
    // Sample `i` of row `y` (raw, at the image's bit depth).
    let sample = |y: usize, i: usize| -> u32 {
        let row = &buf[y * line..(y + 1) * line];
        match bits {
            16 => u32::from(u16::from_be_bytes([row[2 * i], row[2 * i + 1]])),
            8 => u32::from(row[i]),
            _ => {
                let per = 8 / bits;
                let byte = row[i / per];
                let shift = 8 - bits * (i % per + 1);
                u32::from(byte >> shift) & ((1 << bits) - 1)
            }
        }
    };
    let hi = |v: u32| -> u8 { if bits == 16 { (v >> 8) as u8 } else { v as u8 } };
    let be16 = |t: &[u8], k: usize| -> Option<u32> {
        t.get(2 * k..2 * k + 2)
            .map(|b| u32::from(u16::from_be_bytes([b[0], b[1]])))
    };
    // A tRNS value: the `png` crate keeps 16-bit values whole and the low byte below 16 bits.
    let tv = |t: &[u8], k: usize| -> Option<u32> {
        if bits == 16 {
            be16(t, k)
        } else {
            t.get(k).map(|&b| u32::from(b))
        }
    };
    let mut rgba = Vec::with_capacity(w * h * 4);
    let alpha;
    match ct {
        ColorType::Grayscale => {
            let scale = match bits {
                1 => 255,
                2 => 85,
                4 => 17,
                _ => 1,
            };
            // Pillow compares its own sample (scaled at 1 bit, clipped at 16) with the tRNS value; at 1 bit the
            // value itself is first scaled to 0 / 255.
            let t = trns
                .as_deref()
                .and_then(|t| tv(t, 0))
                .map(|t| if bits == 1 { (t * 255).min(255) } else { t });
            alpha = t.is_some();
            for y in 0..h {
                for x in 0..w {
                    let raw = sample(y, x);
                    let g = match bits {
                        16 => raw.min(255) as u8,
                        8 => raw as u8,
                        _ => (raw * scale) as u8,
                    };
                    let clear = t == Some(u32::from(g));
                    rgba.extend_from_slice(&[g, g, g, if clear { 0 } else { 255 }]);
                }
            }
        }
        ColorType::Rgb => {
            let t = trns
                .as_deref()
                .and_then(|t| Some([tv(t, 0)?, tv(t, 1)?, tv(t, 2)?]));
            alpha = t.is_some();
            for y in 0..h {
                for x in 0..w {
                    let c = [
                        hi(sample(y, 3 * x)),
                        hi(sample(y, 3 * x + 1)),
                        hi(sample(y, 3 * x + 2)),
                    ];
                    let clear = t.is_some_and(|t| t == c.map(u32::from));
                    rgba.extend_from_slice(&[c[0], c[1], c[2], if clear { 0 } else { 255 }]);
                }
            }
        }
        ColorType::Indexed => {
            let pal = palette.ok_or_else(|| png_bad("palette image without PLTE"))?;
            let t = trns.unwrap_or_default();
            alpha = !t.is_empty();
            for y in 0..h {
                for x in 0..w {
                    let i = sample(y, x) as usize;
                    // Pillow's palette is zero-filled past PLTE.
                    let c = pal.get(3 * i..3 * i + 3).unwrap_or(&[0, 0, 0]);
                    rgba.extend_from_slice(&[c[0], c[1], c[2], t.get(i).copied().unwrap_or(255)]);
                }
            }
        }
        ColorType::GrayscaleAlpha => {
            alpha = true;
            for y in 0..h {
                for x in 0..w {
                    let (g, a) = (hi(sample(y, 2 * x)), hi(sample(y, 2 * x + 1)));
                    rgba.extend_from_slice(&[g, g, g, a]);
                }
            }
        }
        ColorType::Rgba => {
            alpha = true;
            for y in 0..h {
                for x in 0..w {
                    for k in 0..4 {
                        rgba.push(hi(sample(y, 4 * x + k)));
                    }
                }
            }
        }
    }
    Ok(if alpha {
        composite(&rgba, h as u32, w as u32)
    } else {
        Rgb {
            height: h as u32,
            width: w as u32,
            data: rgba
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|p| [p[0], p[1], p[2]])
                .collect(),
        }
    })
}

fn webp_bad(e: impl fmt::Display) -> ImageError {
    ImageError::Decode {
        format: Format::Webp,
        why: e.to_string(),
    }
}

fn webp(bytes: &[u8]) -> Result<Rgb, ImageError> {
    let mut dec = image_webp::WebPDecoder::new(Cursor::new(bytes)).map_err(webp_bad)?;
    let (w, h) = dec.dimensions();
    check_size(h, w)?;
    if dec.is_animated() {
        return Err(ImageError::Unsupported {
            format: Format::Webp,
            what: "animated WebP".into(),
        });
    }
    let size = dec
        .output_buffer_size()
        .ok_or_else(|| webp_bad("image too large"))?;
    let mut buf = vec![0u8; size];
    dec.read_image(&mut buf).map_err(webp_bad)?;
    Ok(if dec.has_alpha() {
        composite(&buf, h, w)
    } else {
        Rgb {
            height: h,
            width: w,
            data: buf,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_counts() {
        assert_eq!(image_tokens(1024, 1024), 676);
        assert_eq!(image_tokens(4096, 4096), 10_609);
        assert_eq!(image_tokens(1, 1), 1);
        assert_eq!(image_tokens(41, 79), 4);
        assert_eq!(image_tokens(40, 4096), 103);
    }

    #[test]
    fn limits_by_name() {
        assert!(check_size(4096, 4096).is_ok());
        assert_eq!(
            check_size(4097, 10),
            Err(ImageError::Size {
                height: 4097,
                width: 10
            })
        );
        assert!(matches!(check_size(10, 0), Err(ImageError::Size { .. })));
        assert_eq!(decode(b"GIF89a....."), Err(ImageError::UnknownFormat));
    }
}
