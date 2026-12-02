//! Clean-room Live Ear VAD and semantic end-of-turn models:
//!
//! - [`silero`]: Silero VAD (`vad_16k`, 28 F32 tensors, `2.08 MiB` on disk), zero-allocation
//!   per-chunk streaming (`512` samples = `32 ms` @ `16 kHz`) with header-only admission & billing.
//! - [`smart_turn`]: Smart-Turn v3 (`79` F32 tensors, `30.52 MiB`), Whisper 80-mel preprocessing
//!   (`<= 8 s` @ `16 kHz`), 4-layer bidirectional Whisper encoder + attention pooling + 3-layer
//!   classifier MLP with both exact FP32 CPU twin and single-batch Metal GPU execution.

#![forbid(unsafe_code)]

pub mod error;
pub mod silero;
pub mod smart_turn;

pub use error::{EarError, Result};
pub use silero::{
    SILERO_CHUNK_SAMPLES, SILERO_CONTEXT_SAMPLES, SILERO_HIDDEN_SIZE, SILERO_PAD_SAMPLES,
    SILERO_SAMPLE_RATE, SileroAdmitReport, SileroBill, SileroConfig, SileroVad, SileroVadState,
    admit_silero, bill_silero,
};
pub use smart_turn::{
    SMART_TURN_D_MODEL, SMART_TURN_DEFAULT_THRESHOLD, SMART_TURN_ENC_FRAMES, SMART_TURN_FFN_DIM,
    SMART_TURN_HEAD_DIM, SMART_TURN_LAYER_NORM_EPS, SMART_TURN_MAX_AUDIO_SECONDS,
    SMART_TURN_MAX_SAMPLES, SMART_TURN_N_FRAMES, SMART_TURN_N_HEADS, SMART_TURN_N_LAYERS,
    SMART_TURN_N_MELS, SMART_TURN_SAMPLE_RATE, SmartTurnAdmitReport, SmartTurnBill, SmartTurnCpu,
    SmartTurnPreprocessor, SmartTurnV3, SmartTurnWeightsCpu, TurnPrediction, admit_smart_turn,
    bill_smart_turn, extract_smart_turn_mel, gelu_exact, prepare_smart_turn_audio,
};
