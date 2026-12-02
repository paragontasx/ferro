//! 24 kHz TTS audio shaping, breath-pause concatenation, and PCM16/WAV encoding.

use std::f64::consts::PI;

/// Kokoro-82M native output sample rate (24 kHz mono).
pub const KOKORO_SAMPLE_RATE: u32 = 24_000;

/// Default edge fade duration in milliseconds to prevent boundary clicks.
pub const DEFAULT_FADE_MS: f64 = 8.0;

/// Default natural breath pause between concatenated TTS segments in milliseconds.
pub const DEFAULT_BREATH_PAUSE_MS: u32 = 90;

/// Apply an `8 ms` raised-cosine (half-Hann) fade-in and fade-out in place to prevent
/// clicks at segment boundaries.
///
/// The fade length is capped at `pcm.len() / 4` so very short buffers remain audible.
pub fn shape_tts_segment(pcm: &mut [f32], sample_rate: u32) {
    let n = pcm.len();
    if n < 4 || sample_rate == 0 {
        return;
    }
    let target_fade = ((sample_rate as f64) * (DEFAULT_FADE_MS / 1000.0)).round() as usize;
    let fade = target_fade.min(n / 4);
    if fade <= 1 {
        return;
    }

    let denom = (fade - 1) as f64;
    for i in 0..fade {
        let phase = PI * (i as f64) / denom;
        let gain = (0.5 * (1.0 - phase.cos())) as f32;
        pcm[i] *= gain;
        pcm[n - 1 - i] *= gain;
    }
}

/// Concatenate non-empty audio segments separated by a zero-filled breath pause of
/// `pause_ms` milliseconds (`2,160` samples for `90 ms` at `24 kHz`).
pub fn join_segments_with_breath_pause(
    segments: &[Vec<f32>],
    sample_rate: u32,
    pause_ms: u32,
) -> Vec<f32> {
    let non_empty: Vec<&[f32]> = segments
        .iter()
        .map(Vec::as_slice)
        .filter(|s| !s.is_empty())
        .collect();
    if non_empty.is_empty() {
        return Vec::new();
    }

    let pause_samples = ((sample_rate as u64) * (pause_ms as u64) / 1000) as usize;
    let total_audio: usize = non_empty.iter().map(|s| s.len()).sum();
    let total_pauses = pause_samples * (non_empty.len() - 1);

    let mut out = Vec::with_capacity(total_audio + total_pauses);
    for (idx, seg) in non_empty.iter().enumerate() {
        if idx > 0 && pause_samples > 0 {
            out.resize(out.len() + pause_samples, 0.0);
        }
        out.extend_from_slice(seg);
    }
    out
}

/// Convert `f32` audio samples in `[-1.0, 1.0]` to little-endian signed 16-bit PCM bytes.
///
/// Out-of-range values are clamped to `[-1.0, 1.0]`, non-finite values (`NaN`/`±inf`)
/// clamp cleanly (`NaN` -> `0`), and each sample is rounded via `(x * 32767.0).round()`.
pub fn f32_to_pcm16_le(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &sample in samples {
        let clamped = if sample.is_nan() {
            0.0_f32
        } else {
            sample.clamp(-1.0, 1.0)
        };
        let quantized = (clamped * 32_767.0).round() as i16;
        out.extend_from_slice(&quantized.to_le_bytes());
    }
    out
}

/// Encode mono `f32` audio into a standard 44-byte RIFF/WAVE PCM16 LE container.
pub fn encode_wav_pcm16(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let pcm_bytes = f32_to_pcm16_le(samples);
    let data_size = u32::try_from(pcm_bytes.len()).unwrap_or(u32::MAX);
    let riff_size = data_size.saturating_add(36);
    let num_channels: u16 = 1;
    let bits_per_sample: u16 = 16;
    let block_align: u16 = num_channels * (bits_per_sample / 8);
    let byte_rate: u32 = sample_rate.saturating_mul(u32::from(block_align));

    let mut wav = Vec::with_capacity(44 + pcm_bytes.len());
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    wav.extend_from_slice(&1u16.to_le_bytes()); // AudioFormat = 1 (PCM)
    wav.extend_from_slice(&num_channels.to_le_bytes());
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&block_align.to_le_bytes());
    wav.extend_from_slice(&bits_per_sample.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_size.to_le_bytes());
    wav.extend_from_slice(&pcm_bytes);
    wav
}
