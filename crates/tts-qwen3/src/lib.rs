//! Clean-room streaming `Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit` engine on Metal
//! (`#![forbid(unsafe_code)]`).
//!
//! Pipeline stages:
//! 1. Header-only admission (`admit`) & page-rounded Metal memory bill (`bill`).
//! 2. Qwen2 BPE tokenizer, CustomVoice speaker/persona mapping, `0b6` instruct rule,
//!    host-mmap `text_embedding` lookup, and prefill embedding assembly (`prompt`).
//! 3. `28L` Qwen3 Talker (`talker`) + `5L` Qwen3 Code Predictor (`code_predictor`, 15 steps in a
//!    single Metal command buffer).
//! 4. `12Hz` Speech Tokenizer Decoder (`vocoder`: SplitRVQ -> `pre_conv` -> `8L` sliding-window
//!    `pre_transformer` -> `2×` ConvNeXt upsample -> `4×` BigVGAN SnakeBeta upsample).
//! 5. Incremental chunked streaming synthesis with per-frame barge-in cancellation & `5 ms`
//!    linear fade-in (`engine`).

#![forbid(unsafe_code)]

pub mod admit;
pub mod bill;
pub mod code_predictor;
pub mod config;
pub mod engine;
pub mod error;
pub mod kernels;
pub mod prompt;
pub mod speaker_encoder;
pub mod talker;
pub mod vocoder;

pub use admit::{
    EXPECTED_DECODER_TENSOR_COUNT, EXPECTED_ENCODER_TENSOR_COUNT, EXPECTED_MAIN_TENSOR_COUNT,
    EXPECTED_QUANTIZED_LINEAR_COUNT, Qwen3TtsAdmission, TensorSpec, admit_qwen3_tts_dir,
    expected_decoder_tensors, expected_main_tensors,
};
pub use bill::{PAGE_BYTES, Qwen3TtsBill, VocoderPrecision, round_page};
pub use code_predictor::{CodePredictorState, CodePredictorWeights};
pub use config::{
    CodePredictorConfig, DEFAULT_LANGUAGE, DEFAULT_LEFT_CONTEXT_FRAMES, DEFAULT_SPEAKER,
    DEFAULT_STREAMING_INTERVAL_SECS, FADE_IN_SAMPLES, FRAME_RATE_HZ, QuantizationConfig,
    Qwen3TtsConfig, RopeScalingConfig, SAMPLE_RATE, SAMPLES_PER_FRAME, SpeakerEncoderConfig,
    SpeechTokenizerConfig, TalkerConfig, VocoderDecoderConfig,
};
pub use engine::{
    Qwen3SynthParams, Qwen3SynthTrace, Qwen3TtsEngine, StreamingStats, apply_linear_fade_in,
};
pub use error::{Qwen3TtsError, Result};
pub use kernels::{Qwen3Gpu, causal_transpose_conv1d_cpu, snake_beta_cpu};
pub use prompt::{
    MmapTextEmbedding, PreparedPromptTokens, Qwen2Tokenizer, persona_to_instruct,
    resolve_effective_instruct,
};
pub use speaker_encoder::{
    DEFAULT_SPEAKER_CACHE_CAPACITY, MAX_CLONE_AUDIO_SECS, SpeakerEmbedCache, SpeakerEncoder,
    decode_wav_bytes_mono_24k, resolve_base_voice_wav,
};
pub use talker::{
    SamplingConfig, SplitMix64, TALKER_MAX_SEQ, TalkerState, TalkerWeights, sample_talker_token,
};
pub use vocoder::{VocoderDecoder, VocoderTrace};
