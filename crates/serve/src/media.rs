//! Request image decoding, hashing and placeholder expansion.
//!
//! Images arrive in OpenAI `image_url` content parts as `data:` URLs (PNG, JPEG, WebP). This module
//! parses and base64-decodes each URL on the blocking preparation thread, decodes pixels through
//! [`model_inkling2::vision::decode`] (pure Rust, 1..=4096 px per side, alpha composited on the
//! reference checkerboard), hashes the decoded pixels and dimensions with SHA-256 for the prefix
//! ledger, and expands each template `<|unused_200054|>` placeholder id to `⌈H/40⌉ × ⌈W/40⌉` ids.
//!
//! Error messages never echo raw URL payloads or image bytes (§0.3).

use chat::family::inkling2::TOK_IMAGE_PLACEHOLDER;
use chat::family::qwen4::TOK_IMAGE_PAD;
use chat::types::{ApiError, Specials};
use model_inkling2::vision;
use model_qwen4::VisionConfig as Qwen4VisionConfig;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::seam::MediaItem;

/// Family-specific image tokenization and placeholder expansion rules.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum MediaSpec {
    /// Inkling 2 Mini: `<|unused_200054|>` expanded to `ceil(H/40) * ceil(W/40)`.
    #[default]
    Inkling2,
    /// Qwen4 (`qwen4_moe`): `<|image_pad|>` expanded via `smart_resize` `(h_bar / factor) * (w_bar / factor)`.
    /// `None` indicates vision is disabled (`--disable-vision`) or a text-only pack.
    Qwen4(Option<Qwen4VisionConfig>),
}

/// Accepted MIME types in a `data:` URL header (empty and `application/octet-stream` defer to byte
/// sniffing in [`vision::decode`]).
const ACCEPTED_MIMES: &[&str] = &[
    "",
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
    "application/octet-stream",
];

/// One decoded image ready for placeholder expansion and [`MediaItem`] construction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedImage {
    pub height: u32,
    pub width: u32,
    pub tokens: u32,
    /// RGB8 row-major (`height × width × 3` bytes, already composited as [`vision::decode`] returns).
    pub pixels: Vec<u8>,
    /// SHA-256 of `(height_le, width_le, pixels)` for EI-D15 prefix matching.
    pub sha256: [u8; 32],
}

/// SHA-256 binding the image dimensions and decoded RGB8 pixel bytes (EI-D15).
///
/// Binding `height` and `width` ensures two images with the same flat byte sequence but different
/// aspect ratios (e.g. `2 × 3` vs `3 × 2`, both 1 token) never share a hash.
pub fn pixel_hash(height: u32, width: u32, rgb: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(height.to_le_bytes());
    h.update(width.to_le_bytes());
    h.update(rgb);
    h.finalize().into()
}

/// Parse an RFC 2397 base64 `data:` URL into raw image bytes, refusing non-`data:` URLs,
/// unsupported MIME types, non-base64 payloads, and malformed base64 by name (`param`).
pub fn parse_data_url(url: &str, param: &str) -> Result<Vec<u8>, ApiError> {
    let err = |msg: String| ApiError::invalid_value(param, format!("{param}: {msg}"));
    if url.is_empty() {
        return Err(err("must be a non-empty data: URL".into()));
    }
    let has_prefix = |pfx: &str| {
        url.len() >= pfx.len()
            && url.is_char_boundary(pfx.len())
            && url[..pfx.len()].eq_ignore_ascii_case(pfx)
    };
    if has_prefix("http://") || has_prefix("https://") {
        return Err(err(
            "http(s) image URLs are not supported; pass a data: URL (PNG, JPEG, or WebP)".into(),
        ));
    }
    if !has_prefix("data:") {
        return Err(err("must be a data: URL (PNG, JPEG, or WebP)".into()));
    }
    let rest = &url[5..];
    let Some((meta, payload)) = rest.split_once(',') else {
        return Err(err("malformed data: URL (missing comma)".into()));
    };
    let mut parts = meta.split(';');
    let mime = parts.next().unwrap_or("").trim().to_ascii_lowercase();
    if !ACCEPTED_MIMES.contains(&mime.as_str()) {
        return Err(err(format!(
            "unsupported media type `{mime}`; expected image/png, image/jpeg, or image/webp"
        )));
    }
    let is_base64 = parts.any(|p| p.trim().eq_ignore_ascii_case("base64"));
    if !is_base64 {
        return Err(err(
            "image data: URL must be base64-encoded (`;base64,`)".into()
        ));
    }
    decode_base64(payload).map_err(|why| err(format!("invalid base64 image data: {why}")))
}

/// Sentinel stored in `quad` for `=` padding (distinct from 6-bit base64 values `0..=63`;
/// note `b'=' == 61` collides with `'9'`).
const PAD: u8 = 0xFF;

/// Decode standard RFC 4648 base64, ignoring ASCII whitespace (` `, `\t`, `\r`, `\n`).
pub fn decode_base64(input: &str) -> Result<Vec<u8>, &'static str> {
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }

    let mut out = Vec::with_capacity(input.len() / 4 * 3);
    let mut quad = [0u8; 4];
    let mut qlen = 0usize;
    let mut seen_pad = false;

    for &b in input.as_bytes() {
        if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
            continue;
        }
        if seen_pad {
            return Err("trailing characters after padding");
        }
        if b == b'=' {
            quad[qlen] = PAD;
            qlen += 1;
            if qlen == 4 {
                flush_padded(&quad, &mut out)?;
                qlen = 0;
                seen_pad = true;
            }
            continue;
        }
        // Once padding starts inside a quantum, no data char may follow.
        if qlen > 0 && quad[qlen - 1] == PAD {
            return Err("data character after padding");
        }
        let Some(v) = val(b) else {
            return Err("unexpected character");
        };
        quad[qlen] = v;
        qlen += 1;
        if qlen == 4 {
            out.push((quad[0] << 2) | (quad[1] >> 4));
            out.push((quad[1] << 4) | (quad[2] >> 2));
            out.push((quad[2] << 6) | quad[3]);
            qlen = 0;
        }
    }

    match qlen {
        0 => {}
        1 => return Err("truncated base64 quantum"),
        2 => {
            if quad[0] == PAD || quad[1] == PAD {
                return Err("misplaced padding");
            }
            out.push((quad[0] << 2) | (quad[1] >> 4));
        }
        3 => {
            if quad[0] == PAD || quad[1] == PAD || quad[2] == PAD {
                return Err("incomplete padding");
            }
            out.push((quad[0] << 2) | (quad[1] >> 4));
            out.push((quad[1] << 4) | (quad[2] >> 2));
        }
        _ => unreachable!(),
    }

    if out.is_empty() {
        return Err("empty payload");
    }
    Ok(out)
}

fn flush_padded(quad: &[u8; 4], out: &mut Vec<u8>) -> Result<(), &'static str> {
    if quad[0] == PAD || quad[1] == PAD {
        return Err("misplaced padding");
    }
    if quad[2] == PAD && quad[3] == PAD {
        out.push((quad[0] << 2) | (quad[1] >> 4));
        Ok(())
    } else if quad[2] != PAD && quad[3] == PAD {
        out.push((quad[0] << 2) | (quad[1] >> 4));
        out.push((quad[1] << 4) | (quad[2] >> 2));
        Ok(())
    } else {
        Err("misplaced padding")
    }
}

/// Decode one `image_url.url` string into RGB8 pixels, token count, and SHA-256 hash using
/// Inkling 2's 40×40 block tokenization.
pub fn decode_image_url(url: &str, param: &str) -> Result<DecodedImage, ApiError> {
    decode_image_url_for(url, param, &MediaSpec::Inkling2)
}

/// Decode one `image_url.url` string under an explicit [`MediaSpec`].
pub fn decode_image_url_for(
    url: &str,
    param: &str,
    spec: &MediaSpec,
) -> Result<DecodedImage, ApiError> {
    let raw = parse_data_url(url, param)?;
    let rgb = vision::decode(&raw)
        .map_err(|e| ApiError::invalid_value(param, format!("{param}: {e}")))?;
    let tokens = match spec {
        MediaSpec::Inkling2 => vision::image_tokens(rgb.height, rgb.width),
        MediaSpec::Qwen4(Some(vc)) => {
            model_qwen4::merged_image_tokens(rgb.height, rgb.width, vc)
                .map_err(|e| ApiError::invalid_value(param, format!("{param}: {e}")))?
        }
        MediaSpec::Qwen4(None) => {
            return Err(ApiError::unsupported_content(
                param,
                format!(
                    "{param}: images are not supported (vision is disabled or not present in this pack)"
                ),
            ));
        }
    };
    let sha256 = pixel_hash(rgb.height, rgb.width, &rgb.data);
    Ok(DecodedImage {
        height: rgb.height,
        width: rgb.width,
        tokens,
        pixels: rgb.data,
        sha256,
    })
}

/// Extract and decode every `image_url` content part in `messages` in exact template order
/// (Inkling 2 tokenization).
pub fn extract_and_decode(
    messages: &[Value],
    ctx_size: u64,
) -> Result<Vec<DecodedImage>, ApiError> {
    extract_and_decode_for(messages, ctx_size, &MediaSpec::Inkling2)
}

/// Extract and decode every `image_url` content part in `messages` under `spec`.
///
/// Stops early with `400 context_length_exceeded` if the accumulated image tokens already reach
/// `ctx_size`, bounding host pixel memory before decoding excess images.
pub fn extract_and_decode_for(
    messages: &[Value],
    ctx_size: u64,
    spec: &MediaSpec,
) -> Result<Vec<DecodedImage>, ApiError> {
    let mut out = Vec::new();
    let mut total_tokens = 0u64;
    for (msg_idx, msg) in messages.iter().enumerate() {
        let Some(parts) = msg.get("content").and_then(Value::as_array) else {
            continue;
        };
        for (part_idx, part) in parts.iter().enumerate() {
            let Some(obj) = part.as_object() else {
                continue;
            };
            if obj.get("type").and_then(Value::as_str) != Some("image_url") {
                continue;
            }
            let param = format!("messages[{msg_idx}].content[{part_idx}].image_url.url");
            if matches!(spec, MediaSpec::Qwen4(None)) {
                return Err(ApiError::unsupported_content(
                    &param,
                    format!(
                        "{param}: images are not supported (vision is disabled or not present in this pack)"
                    ),
                ));
            }
            let url = obj
                .get("image_url")
                .and_then(Value::as_object)
                .and_then(|iu| iu.get("url"))
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    ApiError::invalid_value(&param, format!("{param}: must be a string"))
                })?;
            let img = decode_image_url_for(url, &param, spec)?;
            total_tokens = total_tokens.saturating_add(u64::from(img.tokens));
            if total_tokens >= ctx_size {
                return Err(ApiError::context_length_exceeded(total_tokens, ctx_size));
            }
            out.push(img);
        }
    }
    Ok(out)
}

/// Expand each `placeholder_id` in `ids` to `img.tokens` consecutive copies and produce the
/// corresponding [`MediaItem`] list.
pub fn expand_placeholders(
    ids: Vec<u32>,
    decoded: Vec<DecodedImage>,
    placeholder_id: u32,
) -> Result<(Vec<u32>, Vec<MediaItem>), ApiError> {
    if decoded.is_empty() {
        return Ok((ids, Vec::new()));
    }
    let extra: usize = decoded.iter().map(|d| d.tokens as usize).sum();
    let mut expanded = Vec::with_capacity(ids.len().saturating_sub(decoded.len()) + extra);
    let mut media = Vec::with_capacity(decoded.len());
    let mut imgs = decoded.into_iter();
    for id in ids {
        if id == placeholder_id {
            let Some(img) = imgs.next() else {
                return Err(ApiError::template_error(
                    "rendered prompt contains more image placeholders than image parts",
                ));
            };
            let first_pos = expanded.len() as u64;
            let count = img.tokens as usize;
            expanded.resize(expanded.len() + count, placeholder_id);
            media.push(MediaItem {
                first_pos,
                rows: img.height,
                cols: img.width,
                pixels: img.pixels,
                sha256: img.sha256,
            });
        } else {
            expanded.push(id);
        }
    }
    if imgs.next().is_some() {
        return Err(ApiError::template_error(
            "rendered prompt contains fewer image placeholders than image parts",
        ));
    }
    Ok((expanded, media))
}

/// Decode any images in `messages` and expand their placeholders in `raw_ids` (Inkling 2 defaults).
pub fn prepare_chat_media(
    messages: &[Value],
    raw_ids: Vec<u32>,
    specials: &Specials,
    ctx_size: u64,
) -> Result<(Vec<u32>, Vec<MediaItem>), ApiError> {
    prepare_chat_media_for(messages, raw_ids, specials, ctx_size, &MediaSpec::Inkling2)
}

/// Decode any images in `messages` and expand their placeholders in `raw_ids` under `spec`.
///
/// Text-only requests take the fast path with zero extra allocation.
pub fn prepare_chat_media_for(
    messages: &[Value],
    raw_ids: Vec<u32>,
    specials: &Specials,
    ctx_size: u64,
    spec: &MediaSpec,
) -> Result<(Vec<u32>, Vec<MediaItem>), ApiError> {
    let decoded = extract_and_decode_for(messages, ctx_size, spec)?;
    if decoded.is_empty() {
        return Ok((raw_ids, Vec::new()));
    }
    let placeholder_tok = match spec {
        MediaSpec::Inkling2 => TOK_IMAGE_PLACEHOLDER,
        MediaSpec::Qwen4(_) => TOK_IMAGE_PAD,
    };
    let placeholder_id = specials
        .added_tokens
        .iter()
        .find(|(s, _)| s == placeholder_tok)
        .map(|&(_, id)| id)
        .ok_or_else(|| {
            ApiError::engine_error(format!(
                "tokenizer lacks image placeholder token {placeholder_tok}"
            ))
        })?;
    expand_placeholders(raw_ids, decoded, placeholder_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_b64(bytes: &[u8]) -> String {
        const T: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in bytes.chunks(3) {
            let b0 = u32::from(chunk[0]);
            let b1 = chunk.get(1).copied().map(u32::from).unwrap_or(0);
            let b2 = chunk.get(2).copied().map(u32::from).unwrap_or(0);
            let n = (b0 << 16) | (b1 << 8) | b2;
            out.push(T[((n >> 18) & 63) as usize] as char);
            out.push(T[((n >> 12) & 63) as usize] as char);
            if chunk.len() > 1 {
                out.push(T[((n >> 6) & 63) as usize] as char);
            } else {
                out.push('=');
            }
            if chunk.len() > 2 {
                out.push(T[(n & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
        out
    }

    #[test]
    fn base64_roundtrip_and_whitespace() {
        for sample in [
            &b"a"[..],
            &b"ab"[..],
            &b"abc"[..],
            &b"hello world!"[..],
            &[0u8, 1, 2, 253, 254, 255],
        ] {
            let enc = encode_b64(sample);
            assert_eq!(decode_base64(&enc).unwrap(), sample);
            // Wrapped with CRLF and spaces, and unpadded.
            let wrapped = format!("  {}\r\n", enc.trim_end_matches('='));
            assert_eq!(decode_base64(&wrapped).unwrap(), sample);
        }
        assert!(decode_base64("").is_err());
        assert!(decode_base64("   ").is_err());
        assert!(decode_base64("A").is_err());
        assert!(decode_base64("AB=").is_err());
        assert!(decode_base64("==== ").is_err());
        assert!(decode_base64("AA==AA==").is_err());
        assert!(decode_base64("AA!A").is_err());
    }

    #[test]
    fn data_url_refusals_name_param_and_hide_payload() {
        let p = "messages[0].content[1].image_url.url";
        let secret = "SECRET_BYTES_SHOULD_NEVER_APPEAR";
        for (url, needle) in [
            ("https://example.com/a.png", "http(s)"),
            ("HTTP://example.com/a.png", "http(s)"),
            ("file:///etc/passwd", "data: URL"),
            ("data:image/png;base64", "missing comma"),
            ("data:image/gif;base64,R0lGODlh", "image/gif"),
            ("data:image/png,rawbytes", "base64"),
            (&format!("data:image/png;base64,{secret}!!!"), "base64"),
            ("data:image/png;base64,", "empty"),
        ] {
            let e = parse_data_url(url, p).expect_err(url);
            assert_eq!(e.status, 400, "{url}");
            assert_eq!(e.code, "invalid_value", "{url}");
            assert_eq!(e.param.as_deref(), Some(p), "{url}");
            assert!(e.message.contains(needle), "{url}: {}", e.message);
            assert!(!e.message.contains(secret), "leaked payload: {}", e.message);
        }
        // Mixed-case data URL with charset param is accepted.
        let ok = parse_data_url("DATA:IMAGE/PNG;charset=utf-8;BASE64,AQID", p).unwrap();
        assert_eq!(ok, vec![1, 2, 3]);
    }

    #[test]
    fn pixel_hash_binds_dimensions() {
        let zeros = vec![0u8; 6 * 3];
        assert_ne!(
            pixel_hash(2, 3, &zeros),
            pixel_hash(3, 2, &zeros),
            "different aspect ratios with same pixel bytes must hash differently"
        );
        assert_eq!(pixel_hash(2, 3, &zeros), pixel_hash(2, 3, &zeros));
    }

    #[test]
    fn placeholder_expansion_tracks_positions() {
        let ph = 200_054;
        let ids = vec![10, 20, ph, 30, ph, 40];
        let imgs = vec![
            DecodedImage {
                height: 41,
                width: 79,
                tokens: 4,
                pixels: vec![1; 41 * 79 * 3],
                sha256: [1; 32],
            },
            DecodedImage {
                height: 1,
                width: 1,
                tokens: 1,
                pixels: vec![2; 3],
                sha256: [2; 32],
            },
        ];
        let (out, media) = expand_placeholders(ids, imgs, ph).unwrap();
        assert_eq!(out, vec![10, 20, ph, ph, ph, ph, 30, ph, 40]);
        assert_eq!(media.len(), 2);
        assert_eq!(
            (media[0].first_pos, media[0].rows, media[0].cols),
            (2, 41, 79)
        );
        assert_eq!(
            (media[1].first_pos, media[1].rows, media[1].cols),
            (7, 1, 1)
        );
    }
}
