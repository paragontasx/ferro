//! Clean-room Rust TTS frontend for Kokoro-82M and Lowatt voice pipelines.
//!
//! Provides:
//! - [`speech_norm`]: Natural spoken-English text normalization, sentence coalescing
//!   (`<= 280` chars), phone-number cadence spanning, and Kokoro voice blend parsing.
//! - [`g2p`]: Pure-Rust English Grapheme-to-Phoneme converter targeting Kokoro-82M's
//!   114-symbol IPA alphabet (with `[word](/ipa/)` override extraction and zero Python/eSpeak deps).
//! - [`vocab`]: Kokoro-82M's exact 114-symbol IPA vocabulary and token-ID mapping.
//! - [`audio_shape`]: 24 kHz raised-cosine edge fades, breath pauses, PCM16 LE, and WAV encoding.

#![forbid(unsafe_code)]

pub mod audio_shape;
pub mod en_lexicon;
pub mod g2p;
pub mod speech_norm;
pub mod vocab;

pub use audio_shape::{
    DEFAULT_BREATH_PAUSE_MS, DEFAULT_FADE_MS, KOKORO_SAMPLE_RATE, encode_wav_pcm16,
    f32_to_pcm16_le, join_segments_with_breath_pause, shape_tts_segment,
};
pub use g2p::{number_to_words, phonemize, phonemize_or_raw};
pub use speech_norm::{
    DEFAULT_MAX_SPAN_CHARS, PHONE_SPEED_SCALE, coalesce_sentences, is_valid_kokoro_voice_spec,
    normalize_for_drama3, normalize_for_drama3_spans, normalize_for_speech,
    normalize_for_speech_spans, parse_voice_spec, split_and_coalesce_spans,
};
pub use vocab::{
    ACTIVE_SYMBOL_COUNT, BOS_TOKEN_ID, EOS_TOKEN_ID, KOKORO_VOCAB, MAX_PHONEME_LEN, VOCAB_SIZE,
    char_to_token_id, filter_to_kokoro_vocab, is_valid_kokoro_char, normalize_american_ipa_char,
    phonemes_to_token_ids, voice_pack_index,
};
