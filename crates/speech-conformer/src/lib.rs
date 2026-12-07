//! Clean-room Parakeet-TDT-0.6B (v2 & v3) BF16 FastConformer ASR engine in Rust and Metal.
//!
//! Components:
//! - [`config`]: `config.json` parser & validator (`preprocessor`, `24L` FastConformer encoder,
//!   `2L` LSTM predictor, TDT joint & parameterized SentencePiece vocabulary — `1024` for v2,
//!   `8192` multilingual for v3).
//! - [`admit`]: Header-only safetensors admission (`697` F32 tensors on disk) and `eval()`-mode
//!   BatchNorm-into-depthwise-conv folding.
//! - [`bill`]: Page-rounded Metal memory bill (`~1.15–1.17 GiB` BF16 weights + scratch + safety).
//! - [`mel`]: Exact 128-mel extractor (`16 kHz`, preemph `0.97`, symmetric Hann `400` padded to
//!   `512`, zero-padded centered STFT, Slaney mel, `ln(mel + 2^-24)`, Bessel `N-1` per-feature norm).
//! - [`subsampling`]: `8x` `DwStridingSubsampling` (`128 -> 16` freq, `T -> T_enc`).
//! - [`conformer`]: `24L` FastConformer (`RelPositionalEncoding`, `RelPositionMultiHeadAttention`
//!   with exact `rel_shift`, Macaron FFN1/FFN2, ConvModule with GLU + folded BN DWConv1d + SiLU).
//! - [`tdt`]: `2L` LSTM (`640`) predictor, Joint (`vocab_size + 1 + durations.len()`), greedy TDT
//!   decoder, SentencePiece reconstruction, and [`ParakeetTdtEngine`].

#![forbid(unsafe_code)]

pub mod admit;
pub mod bill;
pub mod config;
pub mod conformer;
pub mod error;
pub mod mel;
pub mod script_mask;
pub mod subsampling;
pub mod tdt;

pub use admit::{AdmitReport, AdmitStatus, admit_dir, admit_pack, fold_batch_norm_1d};
pub use bill::{ParakeetBill, ParakeetBillParams, bill_dir, compute_bill};
pub use config::{ParakeetConfig, subsampling_out_len};
pub use conformer::{rel_pos_encoding, rel_shift};
pub use error::{ConformerError, Result};
pub use mel::{MelFeatures, ParakeetMelExtractor};
pub use script_mask::{Script, TokenScriptMask, char_script, language_scripts};
pub use tdt::{
    ParakeetTdtEngine, TranscriptResult, TranscriptToken, decode_tokens_to_text, tdt_greedy_decode,
    tdt_greedy_decode_with_mask,
};
