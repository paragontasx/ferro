//! Clean-room audio DSP and neural audio primitives shared by Kokoro, Haru-4B, EmbeddingGemma 2
//! Audio, Silero VAD, Smart-Turn v3, and Parakeet-TDT:
//!
//! - [`resample`]: Exact rational Kaiser-windowed sinc polyphase resampler (`24 kHz ↔ 16 kHz` and
//!   arbitrary `up/down`), offline and click-free streaming.
//! - [`stft`]: Arbitrary-size real FFT (radix-2 + direct small DFT + Bluestein), Hann STFT/ISTFT
//!   with COLA normalization, and Slaney/HTK mel filterbanks (`80`-mel, `128`-mel).
//! - [`conv1d`]: Weight-norm folding (`W = g * v / max(||v||_2, eps)`), general `Conv1D` (causal,
//!   reflect, dilated, depthwise/grouped), and `ConvTranspose1D` with CPU twins + Metal kernels.
//! - [`lstm`]: PyTorch-layout unidirectional and bidirectional LSTM (stateful step + sequence)
//!   with CPU twins + Metal kernels.

#![forbid(unsafe_code)]

pub mod conv1d;
pub mod ctx;
pub mod error;
pub mod lstm;
pub mod resample;
pub mod stft;

pub use ctx::AudioDsp;
pub use error::{DspError, Result};
