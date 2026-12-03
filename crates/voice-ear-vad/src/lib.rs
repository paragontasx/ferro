//! Clean-room Live Ear VAD and semantic end-of-turn models:
//!
//! - [`silero`]: Silero VAD (`vad_16k`, 28 F32 tensors, `2.08 MiB` on disk), zero-allocation
//!   per-chunk streaming (`512` samples = `32 ms` @ `16 kHz`) with header-only admission & billing.
//! - [`smart_turn`]: Smart-Turn v3 (safetensors) & v3.2 (`smart-turn-v3.2-cpu.onnx` INT8/INT32),
//!   fast `< 2 ms` Whisper 80-mel preprocessing (`<= 8 s` @ `16 kHz`), 4-layer bidirectional
//!   Whisper encoder + attention pooling + 3-layer classifier MLP with exact FP32 CPU twin and
//!   single-batch Metal GPU execution.
//! - [`onnx_proto`]: Pure-Rust minimal ONNX `ModelProto` / `GraphProto` Protobuf wire reader
//!   (`#![forbid(unsafe_code)]`) with per-tensor and per-channel linear dequantization.
//! - [`livekit_eot`]: Native Metal LiveKit Turn Detector (`livekit/turn-detector` `v0.4.1-intl`,
//!   pruned `Qwen2ForCausalLM`, 24L, H=896, inter=1216, 14Q/2KV) running 24 layers + last-token
//!   `lm_head` + `P(<|im_end|>)` in a single Metal command buffer.

#![forbid(unsafe_code)]

pub mod error;
pub mod livekit_eot;
pub mod onnx_proto;
pub mod silero;
pub mod smart_turn;

pub use error::{EarError, Result};
pub use livekit_eot::{
    CpuEmbeddingTable, Int8SymWeightCpu, LIVEKIT_DEFAULT_EN_THRESHOLD, LIVEKIT_EOS_TOKEN_ID,
    LIVEKIT_MAX_TOKENS, LiveKitAdmitReport, LiveKitBill, LiveKitConfig, LiveKitPrediction,
    LiveKitTurnDetector, LiveKitTurnDetectorCpu, LiveKitWeightsCpu, Qwen2LayerWeightsCpu,
    TurnMessage, admit_livekit_eot, bill_livekit_eot, format_chatml_for_eot,
};
pub use onnx_proto::{
    OnnxDataType, OnnxGraph, OnnxNode, OnnxTensor, dequantize_linear_weight, transpose_2d,
};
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
