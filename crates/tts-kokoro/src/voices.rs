//! Voice pack loading, caching, weighted blending, and phoneme-length style indexing.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use safetensors_mmap::{Dtype, Shard};

use crate::admit::VOICE_TENSOR_KEY;
use crate::error::{KokoroError, Result};

/// A resolved Kokoro voice pack (`[rows, 256]` F32, typically `[510, 256]`).
#[derive(Clone, Debug, PartialEq)]
pub struct VoicePack {
    pub rows: usize,
    pub style_dim: usize,
    /// Flattened `[rows, 2 * style_dim]` F32 values (`[..style_dim]` = `s_ref`, `[style_dim..]` = `s_dur`).
    pub data: Vec<f32>,
}

impl VoicePack {
    /// Creates a `VoicePack` from raw `[rows, 2 * style_dim]` F32 data.
    pub fn new(rows: usize, style_dim: usize, data: Vec<f32>) -> Result<Self> {
        if rows == 0 || style_dim == 0 {
            return Err(KokoroError::Voice(
                "voice pack rows and style_dim must be >= 1".into(),
            ));
        }
        let expected = rows * 2 * style_dim;
        if data.len() != expected {
            return Err(KokoroError::Voice(format!(
                "voice pack len {} != rows({rows}) * 2 * style_dim({style_dim}) ({expected})",
                data.len()
            )));
        }
        Ok(VoicePack {
            rows,
            style_dim,
            data,
        })
    }

    /// Returns the full `[2 * style_dim]` style vector `pack[clamp(phoneme_len - 1, 0, rows - 1)]`.
    pub fn row_for_phoneme_len(&self, phoneme_len: usize) -> &[f32] {
        let idx = phoneme_len.saturating_sub(1).min(self.rows - 1);
        let stride = 2 * self.style_dim;
        &self.data[idx * stride..(idx + 1) * stride]
    }

    /// Splits `ref_s = pack[clamp(phoneme_len - 1, 0, rows - 1)]` into `(s_ref, s_dur)`.
    ///
    /// - `s_ref = ref_s[..style_dim]` (used by `decoder` and ISTFTNet `generator`).
    /// - `s_dur = ref_s[style_dim..]` (used by `predictor`).
    pub fn split_for_phoneme_len(&self, phoneme_len: usize) -> (&[f32], &[f32]) {
        let row = self.row_for_phoneme_len(phoneme_len);
        row.split_at(self.style_dim)
    }
}

/// Parses a voice specification into `(voice_name, normalized_weight)` pairs summing to `1.0`.
///
/// Examples:
/// - `"af_heart"` → `[("af_heart", 1.0)]`
/// - `"af_heart:0.7,af_bella:0.3"` → `[("af_heart", 0.7), ("af_bella", 0.3)]`
/// - `"af_heart:7,af_bella:3"` → `[("af_heart", 0.7), ("af_bella", 0.3)]`
pub fn parse_voice_spec(spec: &str) -> Result<Vec<(String, f32)>> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(KokoroError::Voice("voice spec must not be empty".into()));
    }

    let mut raw = Vec::new();
    let mut sum = 0.0_f64;

    for part in trimmed.split(',') {
        let part = part.trim();
        if part.is_empty() {
            return Err(KokoroError::Voice(format!(
                "empty component in voice spec `{spec}`"
            )));
        }
        let (name, weight) = match part.split_once(':') {
            Some((n, w_str)) => {
                let name = n.trim();
                let w: f32 = w_str.trim().parse().map_err(|_| {
                    KokoroError::Voice(format!("invalid weight `{w_str}` in voice spec `{spec}`"))
                })?;
                (name, w)
            }
            None => (part, 1.0_f32),
        };
        if name.is_empty() || name.contains('/') || name.contains('\\') || name.contains("..") {
            return Err(KokoroError::Voice(format!(
                "invalid voice name `{name}` in spec `{spec}`"
            )));
        }
        if !weight.is_finite() || weight <= 0.0 {
            return Err(KokoroError::Voice(format!(
                "voice weight for `{name}` must be finite and > 0, got {weight}"
            )));
        }
        sum += f64::from(weight);
        raw.push((name.to_string(), f64::from(weight)));
    }

    if sum <= 0.0 || !sum.is_finite() {
        return Err(KokoroError::Voice(format!(
            "voice weights sum to invalid value {sum}"
        )));
    }

    Ok(raw
        .into_iter()
        .map(|(n, w)| (n, (w / sum) as f32))
        .collect())
}

/// Blends multiple voice packs using `(pack, weight)` pairs (linear weighted sum).
pub fn blend_voice_packs(components: &[(&VoicePack, f32)]) -> Result<VoicePack> {
    if components.is_empty() {
        return Err(KokoroError::Voice("cannot blend zero voice packs".into()));
    }
    let rows = components[0].0.rows;
    let style_dim = components[0].0.style_dim;
    let total = rows * 2 * style_dim;
    for (p, _) in components.iter().skip(1) {
        if p.rows != rows || p.style_dim != style_dim {
            return Err(KokoroError::Voice(format!(
                "cannot blend voice packs of differing shapes ({}x{} vs {}x{})",
                rows, style_dim, p.rows, p.style_dim
            )));
        }
    }

    if components.len() == 1 && (components[0].1 - 1.0).abs() < 1e-7 {
        return Ok(components[0].0.clone());
    }

    let mut data = vec![0.0_f32; total];
    for &(pack, w) in components {
        for (dst, &src) in data.iter_mut().zip(pack.data.iter()) {
            *dst += src * w;
        }
    }
    Ok(VoicePack {
        rows,
        style_dim,
        data,
    })
}

/// Thread-safe cache of Kokoro voice packs loaded from `voices/*.safetensors`.
pub struct VoiceStore {
    voices_dir: PathBuf,
    style_dim: usize,
    available: Vec<String>,
    cache: RwLock<HashMap<String, Arc<VoicePack>>>,
}

impl VoiceStore {
    /// Creates a `VoiceStore` backed by `voices_dir`.
    pub fn new(voices_dir: PathBuf, style_dim: usize, available: Vec<String>) -> Self {
        VoiceStore {
            voices_dir,
            style_dim,
            available,
            cache: RwLock::new(HashMap::new()),
        }
    }

    /// Creates an in-memory `VoiceStore` (for synthetic tests without disk voice files).
    pub fn from_in_memory(style_dim: usize, packs: HashMap<String, VoicePack>) -> Self {
        let mut available: Vec<String> = packs.keys().cloned().collect();
        available.sort();
        let cache = packs.into_iter().map(|(k, v)| (k, Arc::new(v))).collect();
        VoiceStore {
            voices_dir: PathBuf::new(),
            style_dim,
            available,
            cache: RwLock::new(cache),
        }
    }

    /// Lists discovered voice names.
    pub fn available_voices(&self) -> &[String] {
        &self.available
    }

    /// Loads (or retrieves from cache) a single named voice pack.
    pub fn get_voice(&self, name: &str) -> Result<Arc<VoicePack>> {
        if let Some(v) = self.cache.read().expect("voice cache read").get(name) {
            return Ok(Arc::clone(v));
        }

        let path = self.voices_dir.join(format!("{name}.safetensors"));
        if !path.is_file() {
            return Err(KokoroError::Voice(format!(
                "voice `{name}` not found at `{}`",
                path.display()
            )));
        }
        let pack = Arc::new(load_voice_safetensors(&path, self.style_dim)?);
        let mut guard = self.cache.write().expect("voice cache write");
        let entry = guard
            .entry(name.to_string())
            .or_insert_with(|| Arc::clone(&pack));
        Ok(Arc::clone(entry))
    }

    /// Resolves a voice specification (`"af_heart"` or `"af_heart:0.7,af_bella:0.3"`), normalizing
    /// blend weights to sum to `1.0`.
    pub fn resolve_voice_pack(&self, spec: &str) -> Result<VoicePack> {
        let parsed = parse_voice_spec(spec)?;
        if parsed.len() == 1 {
            let p = self.get_voice(&parsed[0].0)?;
            return Ok((*p).clone());
        }
        let mut loaded = Vec::with_capacity(parsed.len());
        for (name, w) in parsed {
            loaded.push((self.get_voice(&name)?, w));
        }
        let refs: Vec<(&VoicePack, f32)> = loaded.iter().map(|(p, w)| (p.as_ref(), *w)).collect();
        blend_voice_packs(&refs)
    }
}

/// Loads a single voice pack `.safetensors` file (`voice` tensor `[N, 1, 2*style_dim]` F32).
pub fn load_voice_safetensors(path: &Path, style_dim: usize) -> Result<VoicePack> {
    let shard = Shard::open(path)?;
    let Some(t) = shard.tensors().iter().find(|t| t.name == VOICE_TENSOR_KEY) else {
        return Err(KokoroError::Voice(format!(
            "voice pack `{}` missing `{VOICE_TENSOR_KEY}` tensor",
            path.display()
        )));
    };
    if t.dtype != Some(Dtype::F32) {
        return Err(KokoroError::Voice(format!(
            "voice pack `{}` dtype `{}`, expected `F32`",
            path.display(),
            t.dtype_raw
        )));
    }
    let width = (2 * style_dim) as u64;
    if t.shape.len() != 3 || t.shape[0] == 0 || t.shape[1] != 1 || t.shape[2] != width {
        return Err(KokoroError::Voice(format!(
            "voice pack `{}` shape {:?}, expected [N, 1, {width}]",
            path.display(),
            t.shape
        )));
    }
    let bytes = shard.bytes(t);
    let data: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    VoicePack::new(t.shape[0] as usize, style_dim, data)
}
