//! Clean-room Kokoro-82M neural TTS engine on CPU and Metal (`#![forbid(unsafe_code)]`).
//!
//! Pipeline stages:
//! 1. Header-only admission (`admit`) & preflight memory bill (`bill`) + voice blending (`voices`).
//! 2. `plbert` (12-iteration shared ALBERT) + `bert_encoder` (`albert`).
//! 3. `text_encoder` (3× Conv1d + LayerNorm + LeakyReLU(0.2) + BiLSTM) (`text_enc`).
//! 4. `ProsodyPredictor` (`DurationEncoder` + monotonic alignment + `F0`/`N` `AdainResBlk1d`) (`predictor`).
//! 5. `Decoder` + ISTFTNet `Generator` (`m_source`, `AdaINResBlock1` + Snake, periodic Hann COLA ISTFT) (`decoder`, `istftnet`).

#![forbid(unsafe_code)]

pub mod admit;
pub mod albert;
pub mod bill;
pub mod config;
pub mod decoder;
pub mod engine;
pub mod error;
pub mod istftnet;
pub mod kernels;
pub mod predictor;
pub mod text_enc;
pub mod voices;

pub use admit::{KokoroAdmission, admit_kokoro_dir, expected_tensor_shapes};
pub use bill::{KokoroBill, KokoroPrecision, PAGE_BYTES, round_page};
pub use config::{IstftNetConfig, KokoroConfig, MAX_FRAMES_PER_PHONEME, PlbertConfig, SAMPLE_RATE};
pub use engine::{KokoroAudio, KokoroEngine, KokoroTrace};
pub use error::{KokoroError, Result};
pub use istftnet::SourceMode;
pub use voices::{VoicePack, VoiceStore, blend_voice_packs, parse_voice_spec};
