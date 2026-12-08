//! Voice preset resolution (`~/.lowatt/voices/<name>.{wav,txt}`) and GPU-resident LRU voice-prefix
//! cache storing BOTH encoded Fish DAC reference codes AND post-reference `(Backbone, Tower)` states.

use std::fs;
use std::path::{Path, PathBuf};

use gpu_rt::Backend;
use sha2::{Digest, Sha256};

use crate::backbone::BackboneStateSnapshot;
use crate::config::{DEFAULT_VOICE_CACHE_CAPACITY, DEFAULT_VOICE_NAME, NUM_CODEBOOKS};
use crate::error::{Drama3Error, Result};
use crate::tower::TowerStateSnapshot;

/// Cache key uniquely identifying a reference voice `(audio_sha256, ref_text)`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct VoiceCacheKey {
    pub audio_sha256: [u8; 32],
    pub ref_text: String,
}

impl VoiceCacheKey {
    pub fn zero_shot() -> Self {
        Self {
            audio_sha256: [0u8; 32],
            ref_text: String::new(),
        }
    }

    pub fn from_reference(wav_bytes: &[u8], ref_text: &str) -> Self {
        let mut h = Sha256::new();
        h.update(wav_bytes);
        let digest: [u8; 32] = h.finalize().into();
        Self {
            audio_sha256: digest,
            ref_text: ref_text.trim().to_string(),
        }
    }
}

/// How the caller specifies which voice to synthesize with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VoiceSpec {
    /// Named voice preset resolved under `~/.lowatt/voices/<name>.{wav,txt}` (mapping legacy
    /// Kokoro / Qwen3 / Haru presets to the default Drama 3 live voice).
    Named(String),
    /// Explicit reference audio WAV + transcript.
    Files { wav_path: PathBuf, ref_text: String },
    /// Explicit zero-shot mode (no reference audio).
    ZeroShot,
}

/// Resolved voice files ready for lookup or encoding.
#[derive(Clone, Debug)]
pub enum ResolvedVoice {
    Reference {
        label: String,
        wav_path: PathBuf,
        ref_text: String,
    },
    ZeroShot,
}

/// Default voice preset directory (`$LOWATT_VOICES_DIR` or `~/.lowatt/voices`).
pub fn default_voices_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("LOWATT_VOICES_DIR")
        && !dir.trim().is_empty()
    {
        return PathBuf::from(dir);
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".lowatt").join("voices");
    }
    PathBuf::from(".lowatt/voices")
}

/// Returns `true` when `name` is a legacy Kokoro / Qwen3 / Haru preset alias that should route
/// to `--live-voice` when Drama 3 is active.
pub fn is_legacy_preset_alias(name: &str) -> bool {
    let lower = name.trim().to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "" | "default"
            | "alloy"
            | "echo"
            | "fable"
            | "onyx"
            | "nova"
            | "shimmer"
            | "haru-warm"
            | "haru_warm"
            | "serena"
            | "vivian"
            | "ryan"
            | "aiden"
            | "uncle_fu"
            | "dylan"
            | "eric"
            | "ono_anna"
            | "sohee"
    ) {
        return true;
    }
    const KOKORO_PREFIXES: &[&str] = &[
        "af_", "am_", "bf_", "bm_", "ef_", "em_", "ff_", "hf_", "hm_", "if_", "im_", "jf_", "jm_",
        "pf_", "pm_", "zf_", "zm_",
    ];
    KOKORO_PREFIXES.iter().any(|p| lower.starts_with(p))
}

/// Resolves a voice name against `voices_dir`, mapping legacy preset aliases to `fallback_voice`.
pub fn resolve_voice_in_dir(
    spec: &VoiceSpec,
    voices_dir: &Path,
    fallback_voice: &str,
) -> Result<ResolvedVoice> {
    match spec {
        VoiceSpec::ZeroShot => Ok(ResolvedVoice::ZeroShot),
        VoiceSpec::Files { wav_path, ref_text } => {
            if !wav_path.is_file() {
                return Err(Drama3Error::InvalidInput(format!(
                    "reference wav not found: {}",
                    wav_path.display()
                )));
            }
            let label = wav_path
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "custom".into());
            Ok(ResolvedVoice::Reference {
                label,
                wav_path: wav_path.clone(),
                ref_text: ref_text.trim().to_string(),
            })
        }
        VoiceSpec::Named(raw) => {
            let trimmed = raw.trim();
            let candidate = if is_legacy_preset_alias(trimmed) {
                fallback_voice
            } else {
                trimmed
            };

            // Try exact candidate first, then fallback_voice (if different), then DEFAULT_VOICE_NAME.
            let mut tries = vec![candidate];
            if fallback_voice != candidate {
                tries.push(fallback_voice);
            }
            if DEFAULT_VOICE_NAME != candidate && DEFAULT_VOICE_NAME != fallback_voice {
                tries.push(DEFAULT_VOICE_NAME);
            }
            for name in tries {
                if name.is_empty()
                    || name.contains('/')
                    || name.contains('\\')
                    || name.contains("..")
                {
                    continue;
                }
                let wav = voices_dir.join(format!("{name}.wav"));
                let txt = voices_dir.join(format!("{name}.txt"));
                if wav.is_file() && txt.is_file() {
                    let ref_text = fs::read_to_string(&txt)?.trim().to_string();
                    if !ref_text.is_empty() {
                        return Ok(ResolvedVoice::Reference {
                            label: name.to_string(),
                            wav_path: wav,
                            ref_text,
                        });
                    }
                }
            }
            // Fall back cleanly to zero-shot if no reference voice files exist on disk yet.
            Ok(ResolvedVoice::ZeroShot)
        }
    }
}

/// One cached voice entry containing encoded Fish DAC tokens + prefilled GPU checkpoints.
pub struct CachedVoicePrefix<B: Backend> {
    pub key: VoiceCacheKey,
    pub label: String,
    pub ref_codes: Vec<[u32; NUM_CODEBOOKS]>,
    pub prefix_len: usize,
    pub bb_snapshot: BackboneStateSnapshot<B>,
    pub tw_snapshot: TowerStateSnapshot<B>,
    /// Last `<= 16` semantic/text token IDs of the reference prefix (seeds the repetition window).
    pub tail_history: Vec<u32>,
}

/// GPU-resident LRU cache of prefilled voice-clone prefixes (`default capacity = 8`).
pub struct VoicePrefixCache<B: Backend> {
    capacity: usize,
    entries: Vec<CachedVoicePrefix<B>>,
}

impl<B: Backend> VoicePrefixCache<B> {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: Vec::new(),
        }
    }

    pub fn with_default_capacity() -> Self {
        Self::new(DEFAULT_VOICE_CACHE_CAPACITY)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Looks up `key`, promoting it to MRU (back of `entries`) on hit.
    pub fn get_mut(&mut self, key: &VoiceCacheKey) -> Option<&CachedVoicePrefix<B>> {
        let idx = self.entries.iter().position(|e| &e.key == key)?;
        let last = self.entries.len() - 1;
        if idx != last {
            let entry = self.entries.remove(idx);
            self.entries.push(entry);
        }
        self.entries.last()
    }

    /// Inserts or replaces an entry at MRU position, evicting LRU if above `capacity`.
    pub fn insert(&mut self, entry: CachedVoicePrefix<B>) {
        if let Some(idx) = self.entries.iter().position(|e| e.key == entry.key) {
            self.entries.remove(idx);
        } else if self.entries.len() >= self.capacity {
            self.entries.remove(0);
        }
        self.entries.push(entry);
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }
}
